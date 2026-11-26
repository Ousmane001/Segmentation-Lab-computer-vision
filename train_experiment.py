# USAGE
# python train_experiment.py --model unet --output-dir runs/unet_reference

# import the necessary packages
from model.dataset import SegmentationDataset
from model.network import HourGlass, UNet
# from model.network import SimpleConv

from model import config
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from imutils import paths
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import torch
import time
import os
import argparse

from PyQt5.QtCore import QLibraryInfo
# from PySide2.QtCore import QLibraryInfo

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument("--model", choices=("hourglass", "unet"), required=True)
    parser.add_argument("--encoder", nargs="+", type=int, default=(3, 16, 32, 64))
    parser.add_argument("--decoder", nargs="+", type=int, default=(64, 32, 16, 8))
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.INIT_LR)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if len(args.encoder) < 2 or len(args.encoder) != len(args.decoder):
        parser.error("--encoder and --decoder must have the same number of entries (at least two).")
    if any(channel <= 0 for channel in (*args.encoder, *args.decoder)):
        parser.error("Channel counts must be positive.")
    if args.encoder[0] != 3 or args.encoder[-1] != args.decoder[0]:
        parser.error("The encoder must start with 3 RGB channels and end with the decoder's first channel count.")
    downsampling = 2 ** (len(args.encoder) - 1)
    if config.INPUT_IMAGE_HEIGHT % downsampling or config.INPUT_IMAGE_WIDTH % downsampling:
        parser.error("The image height and width must be divisible by 2 to the power of the model depth.")
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.lr < float("inf")):
        parser.error("--epochs, --batch-size and --lr must be positive and finite.")

    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)

    os.makedirs(args.output_dir, exist_ok=True)
    testPath = os.path.join(args.output_dir, os.path.basename(config.TEST_PATH))
    plotPath = os.path.join(args.output_dir, os.path.basename(config.PLOT_PATH))
    modelPath = os.path.join(args.output_dir, os.path.basename(config.BEST_MODEL_PATH))
        
    # load the image and mask filepaths in a sorted manner
    imagePaths = sorted(list(paths.list_images(config.IMAGES_PATH)))
    maskPaths = sorted(list(paths.list_images(config.MASKS_PATH)))

    # partition the data into training and testing splits using 85% of
    # the data for training and the remaining 15% for testing
    # Same function/permutation is applied to images and masks
    split = train_test_split(imagePaths, maskPaths,
                             test_size=config.TEST_SPLIT, random_state=42)

    # unpack the data split
    (trainImages, testImages) = split[:2]
    (trainMasks, testMasks) = split[2:]

    # write the testing image paths to disk so that we can use then
    # when evaluating/testing our model
    print("[INFO] saving testing image paths...")
    f = open(testPath,"w")
    f.write("\n".join(testImages))
    f.close()

    # define transformations
    transforms = transforms.Compose([transforms.ToPILImage(),transforms.Resize((config.INPUT_IMAGE_HEIGHT,config.INPUT_IMAGE_WIDTH)),transforms.ToTensor()])

    # create the train and test datasets
    # load each image with its corresponding mask
    trainDS = SegmentationDataset(imagePaths=trainImages, maskPaths=trainMasks,transforms=transforms)
    testDS = SegmentationDataset(imagePaths=testImages, maskPaths=testMasks,transforms=transforms)
    print(f"[INFO] found {len(trainDS)} examples in the training set...")
    print(f"[INFO] found {len(testDS)} examples in the test set...")

    # create the training and test data loaders: to provide data to the model in batches
    trainLoader = DataLoader(trainDS, shuffle=True,batch_size=args.batch_size, pin_memory=config.PIN_MEMORY,num_workers=os.cpu_count())
    testLoader = DataLoader(testDS, shuffle=False,batch_size=args.batch_size, pin_memory=config.PIN_MEMORY,num_workers=os.cpu_count())

    # initialize the UNet or HourGlass model
    modelClass = {"hourglass": HourGlass, "unet": UNet}[args.model]
    model = modelClass(tuple(args.encoder), tuple(args.decoder))
    # move the model to the selected device: cuda or cpu
    cnnet = model.to(config.DEVICE)
    print(model)

    # initialize loss function and optimizer
    lossFunc = BCEWithLogitsLoss()
    opt = Adam(cnnet.parameters(), lr=args.lr)

    # calculate steps per epoch for training and test set
    trainSteps = len(trainDS) // args.batch_size
    testSteps = len(testDS) // args.batch_size
    # Incorrect if the dataset size is not divisible by the batch size 
    # trainSteps = len(trainLoader)
    # testSteps = len(testLoader)

    # initialize a dictionary to store training history
    H = {"train_loss": [], "test_loss": []}

    # loop over epochs
    print("[INFO] training the network...")
    startTime = time.time()
    for e in tqdm(range(args.epochs)):
        # set the model in training mode
        cnnet.train()

        # initialize the total training and validation loss
        totalTrainLoss = 0
        totalTestLoss = 0

        # loop over the training set
        for (i, (x, y)) in enumerate(trainLoader):
            # send the input to the device
            (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))

            # perform a forward pass and calculate the training loss
            pred = cnnet(x)
            loss = lossFunc(pred, y)

            # first, zero out any previously accumulated gradients, then
            # perform backpropagation, and then update model parameters
            opt.zero_grad()
            loss.backward()
            opt.step()

            # add the loss to the total training loss so far
            totalTrainLoss += loss
            # totalTrainLoss += loss.item()

        # switch off autograd: disables the gradient computation
        with torch.no_grad():
           # set the model in evaluation mode
           cnnet.eval()
           #
           # loop over the validation set
           for (x, y) in testLoader:
                # send the input to the device
                (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
                #
                # make the predictions and calculate the validation loss
                pred = cnnet(x)
                totalTestLoss += lossFunc(pred, y)
                #totalTestLoss += lossFunc(pred, y).item()
                #
                # calculate the average training and validation loss
                avgTrainLoss = totalTrainLoss / trainSteps
                avgTestLoss = totalTestLoss / testSteps
        
        # update our training history
        H["train_loss"].append(avgTrainLoss.cpu().detach().numpy())
        H["test_loss"].append(avgTestLoss.cpu().detach().numpy())           

    # display the total time needed to perform the training
    endTime = time.time()
    print("[INFO] total time taken to train the model: {:.2f}s".format(endTime - startTime))

    # plot the training loss and accuracy
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(H['train_loss'],'o', ls='-', ms=4, markevery=None, linewidth=2.0,label='train loss')
    plt.plot(H['test_loss'],'o', ls='-', ms=4, markevery=None, linewidth=2.0,label='test loss')
    plt.title("training loss on dataset")
    plt.xlabel("epoch #")
    plt.ylabel("loss")
    plt.legend()
    plt.show()
    plt.savefig(plotPath)

    # serialize the model to disk
    torch.save(cnnet, modelPath)
