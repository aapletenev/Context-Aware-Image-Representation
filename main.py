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
def filter_classes(dataset, num_classes):
    indices = [i for i, (_, label) in enumerate(dataset.samples) if label < num_classes]
    return Subset(dataset, indices)



# Step 2: Load the CLIP model with the RN50 backbone
model_type  = 'resnet50'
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

###Imagenet
# Paths to your ImageNet data folders
train_dir = os.getcwd() + "/imagenet-mini/train"
# Define the dataset using ImageFolder and CLIP's preprocess
train_dataset = datasets.ImageFolder(train_dir, transform=preprocess)

# Select only the first 100 classes
num_classes = 100
train_subset = filter_classes(train_dataset, num_classes)


# DataLoader without shuffling
batch_size = 64  # Adjust based on your system's capability
train_loader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=False)


# List of layer names for which you want to register hooks
#for CLIP
#layer_names = ["relu3", "layer1.2.relu3", "layer2.3.relu3", "layer3.5.relu3", "layer4.2.relu3", "attnpool.c_proj"]
#for resnet50
#layer_names = ["relu3", "layer1.2.relu3", "layer2.3.relu3", "layer3.5.relu3", "layer4.2.relu3"]

###collect activations
layer_names = ["layer1"]


# Define the hook function
def get_activation(name, activations_dict):
    def hook(model, input, output):
        activations_dict[name].append(output.detach())
    return hook

# Initialize a dictionary to store activations for each layer
activations = {name: [] for name in layer_names}

# Register hooks for each layer
hooks = []
for name, module in  get_layers():
    if name in layer_names:
        print(name)
        hook = module.register_forward_hook(get_activation(name, activations))
        hooks.append(hook)

# Define a list to store labels
all_labels = []

# Process images and collect activations
for images, labels in tqdm(train_loader, desc="Processing Images"):
    images = images.to(device)
    all_labels.extend(labels.tolist())

    with torch.no_grad():
        _ = model.encode_image(images)

# Concatenate activations for each layer
for name in layer_names:
    activations[name] = torch.cat(activations[name], dim=0)

# Remove hooks
for hook in hooks:
    hook.remove()

#flatten activations
for name in layer_names:
    activations[name] = activations[name].flatten(start_dim=1)




###compute RDM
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

# Example usage
layer_activations = activations[layer_names[0]]  # Replace 'layer_name' with the actual layer name
rdm = compute_rdm(layer_activations, metric='cosine')  # or metric='cosine'

#save rdm
torch.save(rdm, os.getcwd() + "/RDM/" + "rdm_" + model_type + "_" + layer_names[0] + ".pt")

###plot RDM

def plot_rdm(rdm, layer_name):
    """
    Plot a heatmap for the Representation Dissimilarity Matrix (RDM).

    :param rdm: A square tensor representing the RDM.
    :param layer_name: The name of the layer (used for the plot title).
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(rdm, cmap='viridis', square=True)
    plt.title(f'RDM for {layer_name}')
    plt.xlabel('Sample Index')
    plt.ylabel('Sample Index')
    plt.show()

# Example usage
plot_rdm(rdm, layer_names[0])



###get class names of imagenet
# Path to the synset_words.txt file (you need to replace this with the actual path)
synset_words_path = os.getcwd() + "/imagenet-mini/LOC_synset_mapping.txt"

# Read the synset_words.txt file and create a mapping from WordNet ID to class name
id_to_classname = {}
with open(synset_words_path, 'r') as f:
    for line in f.readlines():
        parts = line.strip().split(' ')
        wordnet_id = parts[0]
        class_name = ' '.join(parts[1:])
        id_to_classname[wordnet_id] = class_name

# Assuming 'all_labels' contains WordNet IDs
class_names = list(id_to_classname.values())
class_names = [s[:10] for s in class_names]
label_names = [class_names[label] for label in all_labels]


def plot_rdm(rdm, layer_name, label_names=None):
    """
    Plot a heatmap for the Representation Dissimilarity Matrix (RDM).

    :param rdm: A square tensor representing the RDM.
    :param layer_name: The name of the layer (used for the plot title).
    :param label_names: A list of class names (used for the tick labels).
    """
    # Find the unique classes and the start index of each class
    unique_classes, indices = np.unique(label_names, return_index=True)

    # Plot the RDM
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(rdm, cmap='viridis', square=True, xticklabels=label_names, yticklabels=label_names)
    # Set the ticks at the start of each class and set the tick labels
    ax.set_xticks(indices + 0.5)  # Add 0.5 to center ticks between boxes
    ax.set_yticks(indices + 0.5)
    ax.set_xticklabels(unique_classes, rotation=90, ha="center")
    ax.set_yticklabels(unique_classes, rotation=0, ha="right")
    plt.title(f'RDM for {layer_name}')
    plt.tight_layout()  # Adjust layout to fit everything
    plt.show()

plot_rdm(rdm, layer_names[0], label_names)


