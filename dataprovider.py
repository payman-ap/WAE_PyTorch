from torch.utils import data
import torch
import torchvision
import numpy as np
from torchvision.transforms import transforms
from torch.autograd import Variable

class MyDataset(data.Dataset):
    
    def __init__(self, root, train): 
        
        #self.data = []
        self.root = root
        self.train = train
        f2 = np.load(self.root)
        print('f2',np.shape(f2))
        if self.train:
            f1 = np.reshape(f2, (210000*17,1,21))
        else:
            f1 = np.reshape(f2, (19600*17,1,21))
        print('f1',np.shape(f1))
        #f4 = np.swapaxes(f1,2,0)
        #f3 = np.swapaxes(f4,0,1)
        #f1 = np.random.randn(5100,1,21)

        tensor_x = torch.stack([torch.Tensor(i) for i in f1])

        f2 = tensor_x
        print(np.shape(f2))
        self.data = f2
    
    def __getitem__(self, index):
        
        image = self.data[index]
        
        return image
        

    def __len__(self):
        
        return len(self.data)



class MyDataset_reduced(data.Dataset):
    
    def __init__(self, root, train): 
        
        #self.data = []
        self.root = root
        self.train = train
        f2 = np.load(self.root)
        print('f2',np.shape(f2))
        if self.train:
            f3 = f2[:100,:,:]
            f1 = np.reshape(f3, (100*17,1,21))
        else:
            f3 = f2[:50,:,:]
            f1 = np.reshape(f3, (50*17,1,21))
        print('f1',np.shape(f1))

        tensor_x = torch.stack([torch.Tensor(i) for i in f1])

        f2 = tensor_x
        print(np.shape(f2))
        self.data = f2
    
    def __getitem__(self, index):
        
        image = self.data[index]
        
        return image
        

    def __len__(self):
        
        return len(self.data)


class MyDataset_rand(data.Dataset):
    
    def __init__(self, root, train): 
        
        self.train = train
        
        if self.train:
            f1 = np.random.randn(800, 1, 21) # 51
        else:
            f1 = np.random.randn(700, 1, 21) # 17   np.random.randn(700,1,21)
        

        tensor_x = torch.stack([torch.Tensor(i) for i in f1])

        f2 = tensor_x
        print(np.shape(f2))
        self.data = f2
    
    def __getitem__(self, index):
        
        image = self.data[index]
        
        return image
        

    def __len__(self):
        
        return len(self.data)