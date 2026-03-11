import torch
import torch.nn as nn
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.models import EfficientNet_V2_S_Weights
from PIL import Image
import random
import os
from torchvision import models, transforms
from tqdm import tqdm

IMAGE_SIZE = 299 
# BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
NUM_CLASSES = 50
DEVICE = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

N_MEAN = [0.4700, 0.5159, 0.5666]
N_STD = [0.229, 0.224, 0.225]
TRANSFORM_AUG = transforms.Compose([
    transforms.RandomResizedCrop((224, 224)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
])
TRANSFORM = transforms.Compose([
        transforms.Resize([IMAGE_SIZE, IMAGE_SIZE]),
        transforms.CenterCrop((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=N_MEAN, std=N_STD),
    ])

class BirdDataset(Dataset):
    def __init__(self, train_gt, train_img_dir, inds, transform, aug=None):
        self.images = [{"path": f"{train_img_dir}/{image}", "label": train_gt[image]} for image in train_gt]
        self.images = [self.images[ind] for ind in inds]
        self.transform = transform
        self.aug = aug
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, ind):
        path = self.images[ind]["path"]
        image = Image.open(path).convert("RGB")
        if self.aug:
            image = self.aug(image)
        image = self.transform(image)
        return {"image": image, "label": self.images[ind]["label"]}

def run_epoch(device, model, loader, criterion, optimizer=None, is_train=True):
    if is_train:
        model.train()
    else:
        model.eval()
    
    loss_sum = 0
    accuracy_sum = 0
    for batch in tqdm(loader, leave=False):
        images, labels = batch["image"].to(device), batch["label"].to(device)
        
        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
        
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        loss_sum += loss.item() * labels.shape[0]
        accuracy_sum += (logits.argmax(dim=-1) == labels).sum().item()
    
    return loss_sum / len(loader.dataset), accuracy_sum / len(loader.dataset)

def train_classifier(train_gt, train_img_dir, fast_train=True):
    transform = TRANSFORM
    train_augs = TRANSFORM_AUG
    
    n = len(train_gt)
    inds = list(range(n))
    random.shuffle(inds)
    middle_ind = int(0.8 * n)
    train_inds = inds[:middle_ind]
    test_inds = inds[middle_ind:]
    
    train_dataset = BirdDataset(train_gt, train_img_dir, train_inds, transform, train_augs)
    test_dataset = BirdDataset(train_gt, train_img_dir, test_inds, transform)
    
    if not fast_train:
        BATCH_SIZE = 32
    else:
        BATCH_SIZE = 2
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    
    model = torchvision.models.efficientnet_v2_s(weights=None if fast_train else EfficientNet_V2_S_Weights.DEFAULT)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(1280, NUM_CLASSES)
    )
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5)
    criterion = nn.CrossEntropyLoss()
    
    best_res = 0
    epochs = 1 if fast_train else NUM_EPOCHS
    for i in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(DEVICE, model, train_loader, criterion, optimizer, is_train=True)
        if fast_train:
            return model
        
        test_loss, test_accuracy = run_epoch(DEVICE, model, test_loader, criterion, is_train=False)
        scheduler.step(test_accuracy)
        print(f"EPOCH {i} TRAIN_LOSS {train_loss} TEST_LOSS {test_loss} TRAIN_ACCURACY {train_accuracy} TEST_ACCURACY {test_accuracy}")
        if test_accuracy > best_res:
            best_res = test_accuracy
            if not fast_train:
                torch.save(model.state_dict(), "birds_model.pt")
    
    # model.load_state_dict(torch.load("birds_model.pt", map_location=torch.device("cpu")))
    return model

def classify(model_filename, test_img_dir):
    model = torchvision.models.efficientnet_v2_s(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(1280, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(model_filename, map_location=torch.device("cpu")))
    model.to(DEVICE)
    model.eval()
    result = {}
    transform = TRANSFORM
    for filename in tqdm(os.listdir(test_img_dir)):
        path = f"{test_img_dir}/{filename}"
        image = Image.open(path).convert("RGB")
        image = transform(image).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            label = model(image).argmax(dim=-1).item()
        result[filename] = label
    return result