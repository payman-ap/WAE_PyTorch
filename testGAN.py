import argparse
import torch
import os
import torch.nn as nn
import torch.optim as optim
from torch.utils import data
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchvision.transforms import transforms
from torchvision.utils import save_image
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
import numpy as np
from dataprovider import MyDataset, MyDataset_rand, MyDataset_reduced
from dataproviderY import MyDatasetY, MyDataset_randY, MyDataset_reducedY

torch.manual_seed(123)

parser = argparse.ArgumentParser(description='PyTorch 1D WAE-GAN')
parser.add_argument('-batch_size', type=int, default=100, metavar='N',
                    help='input batch size for training (default: 100)')
parser.add_argument('-epochs', type=int, default=2, help='number of epochs to train (default: 100)')
parser.add_argument('-lr', type=float, default=0.0001, help='learning rate (default: 0.0001)')
parser.add_argument('-dim_h', type=int, default=128, help='hidden dimension (default: 128)')
parser.add_argument('-n_z', type=int, default=8, help='hidden dimension of z (default: 8)')
parser.add_argument('-LAMBDA', type=float, default=10, help='regularization coef GAN term (default: 10)')
parser.add_argument('-n_channel', type=int, default=1, help='input channels (default: 1)')
parser.add_argument('-sigma', type=float, default=1, help='variance of hidden dimension (default: 1)')
args = parser.parse_args()

## you can either use MyDataset, MyDataset_reduced or MyDataset_rand ##
path_train = "datacom\\Xtrain_re.npy"
trainset = MyDataset_reduced(path_train, train=True) # 


path_test = "datacom\\Xtest_re.npy"
testset = MyDataset_reduced(path_test, train=False)  #

train_loader = DataLoader(dataset=trainset,
                          batch_size=args.batch_size,
                          shuffle=True)

test_loader = DataLoader(dataset=testset,
                         batch_size=args.batch_size,
                         shuffle=False)

############################       LABELS       ###############################
path_trainY = "datacom\\Ytrain_re.npy"
trainsetY = MyDataset_reducedY(path_trainY, train=True) # 

path_testY = "datacom\\Ytest_re.npy"
testsetY = MyDataset_reducedY(path_testY, train=False)  #

train_loaderY = DataLoader(dataset=trainsetY,
                          batch_size=args.batch_size,
                          shuffle=True)
test_loaderY = DataLoader(dataset=testsetY,
                         batch_size=args.batch_size,
                         shuffle=False)



def free_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True

def frozen_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()

        self.n_channel = args.n_channel
        self.dim_h = args.dim_h
        self.n_z = args.n_z

        self.main = nn.Sequential(
            nn.Conv1d(self.n_channel, self.dim_h, 4, 2, 1, bias=False),
            nn.ReLU(True),
            nn.Conv1d(self.dim_h, self.dim_h * 2, 4, 2, 1, bias=False),
            nn.BatchNorm1d(self.dim_h * 2),
            nn.ReLU(True),
            nn.Conv1d(self.dim_h * 2, self.dim_h * 4, 4, 2, 1, bias=False),
            nn.BatchNorm1d(self.dim_h * 4),
            nn.ReLU(True),
            nn.Conv1d(self.dim_h * 4, self.dim_h * 8, 4, 2, 1, bias=False),
            nn.BatchNorm1d(self.dim_h * 8),
            nn.ReLU(True),
        )
        self.fc = nn.Linear(self.dim_h * (2 ** 3), self.n_z)

    def forward(self, x):
        x = self.main(x)
        x = x.squeeze()
        x = self.fc(x)
        return x

class Decoder(nn.Module):
    def __init__(self, args):
        super(Decoder, self).__init__()

        self.n_channel = args.n_channel
        self.dim_h = args.dim_h
        self.n_z = args.n_z

        self.proj = nn.Sequential(
            nn.Linear(self.n_z, self.dim_h * 8 * 1),
            nn.ReLU()
        )

        self.main = nn.Sequential(
            
            nn.ConvTranspose1d(self.dim_h * 8, self.dim_h * 4, 2), # self.dim_h * 8, self.dim_h * 4, 3
            nn.BatchNorm1d(self.dim_h * 4),
            nn.ReLU(True),
            nn.ConvTranspose1d(self.dim_h * 4, self.dim_h * 2, 2), # self.dim_h * 4, self.dim_h * 2, 4
            nn.BatchNorm1d(self.dim_h * 2),
            nn.ReLU(True),
            
            nn.ConvTranspose1d(self.dim_h * 2, 16 , 2),
            nn.BatchNorm1d(16),
            nn.ReLU(True),
            
            nn.ConvTranspose1d(16 , 1, 2, stride=2),  # self.dim_h * 2, 1, 11, stride=2
            nn.Sigmoid()
        )

    def forward(self, x):
        #print('decod proj0', np.shape(x))
        x = self.proj(x)
        #print('decod proj1', np.shape(x))
        x = x.view(-1, self.dim_h * 8, 1)
        #print('decod proj2', np.shape(x))
        x = self.main(x)
        #print('decod proj3', np.shape(x))
        return x

class Discriminator(nn.Module):
    def __init__(self, args):
        super(Discriminator, self).__init__()

        self.n_channel = args.n_channel
        self.dim_h = args.dim_h
        self.n_z = args.n_z

        self.main = nn.Sequential(
            nn.Linear(self.n_z, self.dim_h * 4),
            nn.ReLU(True),
            nn.Linear(self.dim_h * 4, self.dim_h * 4),
            nn.ReLU(True),
            nn.Linear(self.dim_h * 4, self.dim_h * 4),
            nn.ReLU(True),
            nn.Linear(self.dim_h * 4, self.dim_h * 4),
            nn.ReLU(True),
            nn.Linear(self.dim_h * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.main(x)
        return x

encoder, decoder, discriminator = Encoder(args), Decoder(args), Discriminator(args)
criterion = nn.MSELoss()

encoder.train()
decoder.train()
discriminator.train()

# Optimizers
enc_optim = optim.Adam(encoder.parameters(), lr = args.lr)
dec_optim = optim.Adam(decoder.parameters(), lr = args.lr)
dis_optim = optim.Adam(discriminator.parameters(), lr = 0.5 * args.lr)

enc_scheduler = StepLR(enc_optim, step_size=30, gamma=0.5)
dec_scheduler = StepLR(dec_optim, step_size=30, gamma=0.5)
dis_scheduler = StepLR(dis_optim, step_size=30, gamma=0.5)

one = torch.Tensor([1])
mone = one * -1



for epoch in range(args.epochs):
    step = 0

    for images in tqdm(train_loader):


        encoder.zero_grad()
        decoder.zero_grad()
        discriminator.zero_grad()

        # ======== Train Discriminator ======== #

        frozen_params(decoder)
        frozen_params(encoder)
        free_params(discriminator)

        z_fake = torch.randn(images.size()[0], args.n_z) * args.sigma

        z_fake2 = iter(train_loaderY)
        z_fake3 = next(z_fake2)
        #print('Im here1')
        d_fake = discriminator(z_fake)
        #print('Im here2')
        z_real = encoder(images)
        #print('z_real_train_discr', np.shape(z_real))
        d_real = discriminator(z_real)

        torch.log(d_fake).mean().backward(mone)
        torch.log(1 - d_real).mean().backward(mone)

        dis_optim.step()

        # ======== Train Generator ======== #

        free_params(decoder)
        free_params(encoder)
        frozen_params(discriminator)

        batch_size = images.size()[0]
        #print('payman image', np.shape(images))
        z_real = encoder(images)
        #print('payman enc', np.shape(z_real))
        x_recon = decoder(z_real)
        #print('payman x_recon', np.shape(x_recon), 'payman images', np.shape(images))
        d_real = discriminator(encoder(Variable(images.data)))
        #print('payman d_real', np.shape(d_real))
        #print(d_real)
        recon_loss = criterion(x_recon, z_fake3) # images
        d_loss = args.LAMBDA * (torch.log(d_real)).mean()

        recon_loss.backward(one)
        d_loss.backward(mone)

        enc_optim.step()
        dec_optim.step()

        step += 1

        if (step + 1) % 1 == 0:
            print("Epoch: [%d/%d], Step: [%d/%d], Reconstruction Loss: %.4f" %
                  (epoch + 1, args.epochs, step + 1, len(train_loader), recon_loss.data.item()))

    
    
    if (epoch + 1) % 1 == 0:
        #print('payman zreal', np.shape(z_real))
        batch_size = 100
        test_iter = iter(test_loader)
        #print('payman testiter', np.shape(test_iter))
        test_data = next(test_iter)

        test_iterY = iter(test_loaderY)
        #print('payman testiter', np.shape(test_iterY))
        test_dataY = next(test_iterY)

        #print('payman testdata', np.shape(test_data))
        #print('payman testdata0', np.shape(Variable(test_data)))
        #print('payman testdata0', np.shape(Variable(test_data[0])))
        z_real = encoder(Variable(test_data).cpu())
        reconst = decoder(z_real).cpu().view(batch_size, 1, 8)  # reconst = decoder(torch.randn_like(z_real)).cpu().view(batch_size, 1, 21)
        #print('payman before final loss')
        recon_loss_final = criterion(reconst, test_dataY) # images

        print('loss_final',recon_loss_final)
        #print('payman one comp.', test_data[0])

        # z_real = encoder(Variable(test_data[0]).cpu())
        # reconst = decoder(torch.randn_like(z_real)).cpu().view(batch_size, 1, 28, 28)
"""
        if not os.path.isdir('./data/reconst_images'):
            os.makedirs('data/reconst_images')

        save_image(test_data[0].view(batch_size, 1, 28, 28), './data/reconst_images/wae_gan_input.png')
        save_image(reconst.data, './data/reconst_images/wae_gan_images_%d.png' % (epoch + 1))   """