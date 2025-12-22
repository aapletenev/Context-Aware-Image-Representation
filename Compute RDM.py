import torch
import clip
import os
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm  # Import tqdm for the progress bar
import torch.nn.functional as F
from torch.utils.data import Subset
import gc

###Functions######
# Define a function to filter classes

# Define a function to filter classes
def filter_classes(dataset, num_classes):
    indices = [i for i, (_, label) in enumerate(dataset.samples) if label < num_classes]
    return Subset(dataset, indices)

# Define the hook function
def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook


# Define the hook function
def get_activation(name, activations_dict):
    def hook(model, input, output):
        activations_dict[name].append(output.detach())
    return hook


def compute_rdm(activations, metric='cosine'):
    """
    Compute the Representation Dissimilarity Matrix (RDM) for given activations.

    :param activations: Tensor of shape (n_samples, n_features)
    :param metric: String, either 'euclidean' or 'cosine'
    :return: RDM, a tensor of shape (n_samples, n_samples)
    """
    n_samples = activations.shape[0]
    rdm = torch.zeros((n_samples, n_samples), device=activations.device)

    for i in range(n_samples):
        if i % 100 == 0:
            print(f"Processing {i}th sample...")
            torch.cuda.empty_cache()
        for j in range(i + 1, n_samples):
            if metric == 'euclidean':
                distance = torch.norm(activations[i] - activations[j])
            elif metric == 'cosine':
                distance = 1 - F.cosine_similarity(activations[i].unsqueeze(0), activations[j].unsqueeze(0))
            rdm[i, j] = rdm[j, i] = distance

    return rdm

def collect_activations(layer_names, model_type='clip', num_classes=200, batch_size=64, collect_output=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load the model based on model_type
    if model_type == 'clip':
        model, preprocess = clip.load("RN50", device=device)
        get_layers = lambda: model.visual.named_modules()  # CLIP specific layer naming
    elif model_type == 'resnet50':
        model = models.resnet50(pretrained=True).to(device)
        model.eval()
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        get_layers = lambda: model.named_modules()

    # Define the ImageNet dataset
    train_dir = os.getcwd() + "/imagenet-mini/train"
    train_dataset = datasets.ImageFolder(train_dir, transform=preprocess)

    train_subset = filter_classes(train_dataset, num_classes)
    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=False)

    # Initialize a dictionary to store activations or model outputs
    data_collected = {name: [] for name in layer_names} if not collect_output else []

    # Register hooks for each layer if not collecting model output
    hooks = []
    if not collect_output:
        for name, module in get_layers():
            if name in layer_names:
                print(name)
                hook = module.register_forward_hook(get_activation(name, data_collected))
                hooks.append(hook)

    # Process images and collect data
    for images, _ in tqdm(train_loader, desc="Processing Images"):
        images = images.to(device)
        with torch.no_grad():
            output = model.encode_image(images) if model_type == 'clip' else model(images)
            if collect_output:
                data_collected.append(output)

    # Clean up hooks if used
    for hook in hooks:
        hook.remove()

    del model, train_dataset, train_subset, train_loader
    gc.collect()
    torch.cuda.empty_cache()

    # Concatenate and flatten data
    if not collect_output:
        for name in layer_names:
            data_collected[name] = torch.cat(data_collected[name], dim=0).flatten(start_dim=1)
    else:
        data_collected = torch.cat(data_collected, dim=0)

    return data_collected


model_type = 'resnet50' #or 'clip'
#layer_names_all =  ['layer3.5.relu', 'layer4.2.relu']
layer_names_all =  ['layer1']
num_classes = 1000

for layer_name in layer_names_all:
  print(layer_name)
  activations = collect_activations([layer_name], model_type = model_type, num_classes = num_classes)

  # file_name = '/content/' + "CLIP_" + layer_name + ".pt"
  # torch.save(activations[layer_name], file_name)
  # files.download(file_name)
  # os.remove(file_name)
  # del activations
  # gc.collect()
  # torch.cuda.empty_cache()

  #compute and save rdm
  rdm = compute_rdm(activations[layer_name], metric='cosine')  # or metric='cosine'

  file_name = os.getcwd() + '/RDM/' + "rdm_" + model_type + "_" + layer_name + ".pt"
  torch.save(rdm, file_name)

