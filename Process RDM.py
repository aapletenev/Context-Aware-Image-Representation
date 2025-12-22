import torch
import os
import numpy as np
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Subset
import pandas as pd

num_classes = 100

###Functions######
# Define a function to filter classes
def filter_classes(dataset, num_classes):
    indices = [i for i, (_, label) in enumerate(dataset.samples) if label < num_classes]
    return Subset(dataset, indices)


#get imagenet
###Imagenet
# Paths to your ImageNet data folders
train_dir = os.getcwd() + "/imagenet-mini/train"
# Define the dataset using ImageFolder and CLIP's preprocess
train_dataset = datasets.ImageFolder(train_dir)

# Select only the first 100 classes
train_subset = filter_classes(train_dataset, num_classes)

#collect all labels
all_labels = []
for i in range(len(train_subset)):
    all_labels.append(train_subset[i][1])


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
class_names = [s[:10] for s in class_names] #take only the first 10 characters
label_names = [class_names[label] for label in all_labels]


###high level categories
path_high_level_classes = os.getcwd() + "/imagenet-mini/Imagenet_Classes_grouped.txt"
# Initialize lists for each column
wordnet_ids = []
imagenet_classes = []
high_level_classes = []

# Open the file in read mode
with open(path_high_level_classes, 'r') as file:
    # Skip the header line if there is one
    # next(file)

    # Iterate over each line in the file
    for line in file:
        # Strip whitespace and split by comma
        parts = line.strip().split(', ')

        # Append each part to its respective list
        wordnet_ids.append(parts[0])
        imagenet_classes.append(parts[1])
        high_level_classes.append(parts[2])


# Step 1: Create a list of high-level classes for each image
image_high_level_classes = [high_level_classes[label] for label in all_labels]

# Step 2: Define a sorting key based on the desired order
sort_order = {'insect': 0, 'fish': 1, 'amphibian': 2, 'reptile': 3, 'bird': 4}

# Step 3: Sort the list of high-level classes and the RDM matrix
sorted_indices = sorted(range(len(image_high_level_classes)), key=lambda i: sort_order[image_high_level_classes[i]])
sorted_high_level_classes = [image_high_level_classes[i] for i in sorted_indices]
sorted_label_names = [label_names[i] for i in sorted_indices]



#
###download rdm
layer_names_clip = ["relu3", "layer1.2.relu3", "layer2.3.relu3", "layer3.5.relu3", "layer4.2.relu3"]
layer_names_resnet = ["maxpool", "layer1", "layer2", "layer3", "layer4"]

def get_rdm(model_type, layer_names):
    rdm = {}
    for layer_name in layer_names:
        rdm[layer_name] = torch.load(os.getcwd() + "/RDM/" + "rdm_" + model_type + "_" + layer_name + ".pt", map_location=torch.device('cpu'))
    return rdm


def sort_rdm(rdm_dict, sorted_indices):
    for layer_name in rdm_dict.keys():
        rdm_dict[layer_name] = rdm_dict[layer_name][sorted_indices, :][:, sorted_indices]
    return rdm_dict

rdm_clip = get_rdm("CLIP", layer_names_clip)
rdm_resnet = get_rdm("resnet50", layer_names_resnet)
rdm_clip = sort_rdm(rdm_clip, sorted_indices)
rdm_resnet = sort_rdm(rdm_resnet, sorted_indices)



######plot rdm
def plot_rdm(rdm, layer_name, label_names=None, save_path=None, tick_label_fontsize=8):
    """
    Plot a heatmap for the Representation Dissimilarity Matrix (RDM) and save it as a PNG file.

    :param rdm: A square tensor representing the RDM.
    :param layer_name: The name of the layer (used for the plot title).
    :param label_names: A list of class names (used for the tick labels).
    :param save_path: Path to save the PNG file (if None, the figure is not saved).
    :param tick_label_fontsize: Font size of the tick labels.
    """
    plt.close()

    unique_classes, indices = np.unique(label_names, return_index=True)

    # Plot the RDM
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(rdm, cmap='viridis', square=True, xticklabels=label_names, yticklabels=label_names)
    ax.set_xticks(indices + 0.5)  # Center ticks between boxes
    ax.set_yticks(indices + 0.5)
    ax.set_xticklabels(unique_classes, rotation=90, ha="center", fontsize=tick_label_fontsize)
    ax.set_yticklabels(unique_classes, rotation=0, ha="right", fontsize=tick_label_fontsize)
    plt.title(f'{layer_name}')
    plt.tight_layout()  # Adjust layout

    # Save the figure
    if save_path is not None:
        plt.savefig(save_path, format='png')

    plt.show()

#plot all rdm and save using plot_rdm function
def plot_rdm_all(rdm, model_type, layer_names, label_names=None, tick_label_fontsize=8):
    for i, layer_name in enumerate(layer_names):
        plot_rdm(rdm[layer_name], layer_name, label_names=label_names, save_path=os.getcwd() + "/Plots/" + "rdm_" + model_type + "_" + layer_name + ".png", tick_label_fontsize=tick_label_fontsize)

plot_rdm_all(rdm_clip, "CLIP", layer_names_clip, label_names=sorted_high_level_classes, tick_label_fontsize=12)
plot_rdm_all(rdm_resnet, "resnet50", layer_names_resnet, label_names=sorted_high_level_classes, tick_label_fontsize=12)




####violin plot of RDM values
def extract_lower_triangle(rdm_dict):
    """ Extracts the lower triangular part of RDM matrices in a dictionary. """
    lower_triangular_values = {}
    for layer, matrix in rdm_dict.items():
        lower_triangular_values[layer] = matrix.numpy()[np.tril_indices(matrix.size(0), -1)]
    return lower_triangular_values

# Extract lower triangular parts
lt_rdm_clip = extract_lower_triangle(rdm_clip)
lt_rdm_resnet = extract_lower_triangle(rdm_resnet)


def change_dict_keys(original_dict, new_keys):
    """
    Changes the keys of a dictionary to new keys provided in a list.

    :param original_dict: The dictionary whose keys need to be changed
    :param new_keys: A list of new keys. Length must match the number of keys in original_dict.
    :return: A new dictionary with changed keys
    """
    if len(original_dict) != len(new_keys):
        raise ValueError("The number of new keys must match the number of keys in the dictionary.")

    # Create a list of the original keys
    original_keys = list(original_dict.keys())

    # Create a new dictionary with changed keys
    new_dict = {new_keys[i]: original_dict[original_keys[i]] for i in range(len(new_keys))}

    return new_dict

lt_rdm_clip = change_dict_keys(lt_rdm_clip, [0,1,2,3,4])
lt_rdm_resnet = change_dict_keys(lt_rdm_resnet, [0,1,2,3,4])

# Prepare data for plotting
data = []
for model_type, lt_rdm in zip(["CLIP", "ResNet"], [lt_rdm_clip, lt_rdm_resnet]):
    for layer, values in lt_rdm.items():
        for value in values:
            data.append([layer, value, model_type])

df = pd.DataFrame(data, columns=["Block", "RDM Value", "Model Type"])

# Create violin plot
plt.figure(figsize=(10, 6))
sns.violinplot(x="Block", y="RDM Value", hue="Model Type", data=df, palette="muted", split=True)
plt.title("Violin Plot of RDM Values by Layer and Model Type")
#save
plt.savefig(os.getcwd() + "/Plots/" + "RDM_violin_plot.png", format='png')
plt.show()














####correlations between RDMs
def collect_within_class_rdm_values(RDM, high_level_classes):
    unique_classes = set(high_level_classes)
    within_class_values = []
    within_class_indices = []

    for cls in unique_classes:
        indices = [i for i, x in enumerate(high_level_classes) if x == cls]

        if len(indices) < 2:
            continue

        class_RDM = RDM[indices, :][:, indices] + 0.0000001  # Adding a small value to avoid 0 values
        class_RDM_values = class_RDM.triu(diagonal=1)
        class_RDM_indices = [(indices[i], indices[j]) for i in range(len(indices)) for j in range(i+1, len(indices))]

        # Append non-zero values and corresponding indices
        for value, index_pair in zip(class_RDM_values.flatten(), class_RDM_indices):
            if value != 0:
                within_class_values.append(value)
                within_class_indices.append(index_pair)

    return torch.tensor(within_class_values), within_class_indices



def calculate_rdm_correlations(rdms_clip, rdms_resnet, labels = None, within_class=False):
    """
    Calculate correlations between the lower triangular parts of RDMs within and between
    CLIP and ResNet50 networks by stacking all RDMs together.

    :param rdms_clip: Dictionary of RDMs from CLIP, where key is layer name and value is RDM.
    :param rdms_resnet: Dictionary of RDMs from ResNet50, similar structure to rdms_clip.
    :return: Dictionary of correlation coefficients.
    """
    correlations = {}

    # Function to extract the lower triangular part of RDM
    def preprocess_rdm(rdm, labels = None,  within_class=False):
        if within_class:
            return collect_within_class_rdm_values(rdm, labels)
        else:
            return rdm.tril().flatten()

    # Stack all RDMs
    all_rdms = {name: preprocess_rdm(rdm, labels, within_class) for name, rdm in {**rdms_clip, **rdms_resnet}.items()}
    stacked_rdms = torch.stack(list(all_rdms.values()), dim=0)
    corr_matrix = torch.corrcoef(stacked_rdms)

    return corr_matrix, list(all_rdms.keys())




cor, names = calculate_rdm_correlations(rdm_clip, rdm_resnet)


len_clip = len(rdm_clip)

# Plot the 3 correlation matrix. 1. CLIP, 2. ResNet50, 3. CLIP vs ResNet50
def plot_correlation(cor, names, save_path=None):


    # Set the specific range for the color bar scale based on the correlation values
    vmin_cor = torch.min(cor).item()
    vmax_cor = torch.max(cor).item()

    # Create subplots
    fig, axes = plt.subplots(1, 3, figsize=(30, 8))  # Adjust the figure size as needed

    # Function to add annotations to heatmap
    def annotate_heatmap(ax, data, fmt="0.2f"):
        for y in range(data.shape[0]):
            for x in range(data.shape[1]):
                ax.text(x + 0.5, y + 0.5, format(data[y, x], fmt),
                        ha='center', va='center', color='black')

    # Plot CLIP RDM correlation matrix
    sns.heatmap(cor[:len_clip, :len_clip], cmap='viridis', square=True,
                cbar=False, ax=axes[0], vmin=vmin_cor, vmax=vmax_cor,
                xticklabels=names[:len_clip], yticklabels=names[:len_clip])
    annotate_heatmap(axes[0], cor[:len_clip, :len_clip].numpy())
    axes[0].set_title('CLIP')

    # Plot ResNet50 RDM correlation matrix
    sns.heatmap(cor[len_clip:, len_clip:], cmap='viridis', square=True,
                cbar=False, ax=axes[1], vmin=vmin_cor, vmax=vmax_cor,
                xticklabels=names[len_clip:], yticklabels=names[len_clip:])
    annotate_heatmap(axes[1], cor[len_clip:, len_clip:].numpy())
    axes[1].set_title('ResNet50')

    # Plot CLIP vs ResNet50 RDM correlation matrix
    sns_heatmap = sns.heatmap(cor[:len_clip, len_clip:], cmap='viridis', square=True,
                              cbar=True, ax=axes[2], vmin=vmin_cor, vmax=vmax_cor,
                              xticklabels=names[len_clip:], yticklabels=names[:len_clip])
    annotate_heatmap(axes[2], cor[:len_clip, len_clip:].numpy())
    axes[2].set_title('CLIP vs ResNet50')

    plt.tight_layout()  # Adjust layout
    plt.show()
    #save figure
    plt.savefig(os.getcwd() + "/Plots/" + save_path, format='png')


plot_correlation(cor, names, save_path="correlation.png")

####correlation withing low level classes
cor_l, names_l = calculate_rdm_correlations(rdm_clip, rdm_resnet, labels = sorted_label_names, within_class=True)
plot_correlation(cor_l, names_l, save_path="correlation_low_level.png")

cor_h, names_h = calculate_rdm_correlations(rdm_clip, rdm_resnet, labels = sorted_high_level_classes, within_class=True)
plot_correlation(cor_h, names_h, save_path="correlation_high_level.png")

def  average_within_vs_out(rdm, classes):
    rdm_within = collect_within_class_rdm_values(rdm, classes)
    average_within = torch.mean(rdm_within)
    average_within_out = (rdm.sum() - rdm_within.sum())/(len(rdm.flatten()) - len(rdm_within))
    return average_within_out/average_within

def average_within_vs_out_all(rdms, classes):
    ratios = []
    for layer_name in rdms.keys():
        ratios.append(average_within_vs_out(rdms[layer_name], classes))
    return ratios

ratio_clip_high = average_within_vs_out_all(rdm_clip, sorted_high_level_classes)
ratio_resnet_high = average_within_vs_out_all(rdm_resnet, sorted_high_level_classes)

ratio_clip_low = average_within_vs_out_all(rdm_clip, sorted_label_names)
ratio_resnet_low = average_within_vs_out_all(rdm_resnet, sorted_label_names)

def plot_ratios(ratio_clip, ratio_resnet, layer_names, title = "", save_path=None):
    plt.close()

    # Set global font size
    plt.rcParams.update({'font.size': 14})  # You can adjust the size as needed

    plt.figure(figsize=(12, 10))  # Increased figure size
    # Plot lines and points with increased line and marker size
    plt.plot(ratio_resnet, 'o-', label="ResNet50", linewidth=3, markersize=12)
    plt.plot(ratio_clip, 'o-', label="CLIP", linewidth=3, markersize=12)

    plt.xticks(range(len(layer_names)), layer_names, ha='right')  # Rotate for better readability
    plt.ylabel("Ratio")
    plt.xlabel("Layer")
    plt.legend()
    plt.title(title, fontsize=30)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(os.getcwd() + "/Plots/" + save_path, format='png')
    plt.show()


plot_ratios(ratio_clip_low, ratio_resnet_low, [0,1,2,3,4], title = "Imagenet classes" , save_path= "ratio_low_level.png")
plot_ratios(ratio_clip_high, ratio_resnet_high, [0,2,3,4], title = "Broad classes" , save_path= "ratio_high_level.png")







############pairs of images

###downlod rdm(as we do not want sorted) output of resnet
rdm_clip = get_rdm("CLIP", layer_names_clip)
rdm_resnet = get_rdm("resnet50", layer_names_resnet)

output_resnet = torch.load(os.getcwd() + "/Activations/" + "output_resnet50.pt", map_location=torch.device('cpu'))
#get the the probability of the correct class
output_resnet = output_resnet[range(len(output_resnet)), all_labels]
#plot the histogram


#create a mask the select the top 25% confident
mask_conf = output_resnet > np.quantile(output_resnet, 0.25)

rdm_within, indices_within = collect_within_class_rdm_values(rdm_resnet["layer4"], label_names)
#create the mask for only the min 10%  values of the rdm (most similrar)
mask_rdm = rdm_within < np.quantile(rdm_within, 0.1)
#create another mask where both indices satisfy the mask_conf, the output mask should be the same size as the mask_rdm
mask_conf_rdm  = torch.tensor([mask_conf[i[0]]*mask_conf[i[1]] for i in indices_within])

#find the indices that satisfy the mask_conf_rdm and mask_rdm
ind_true = torch.nonzero(mask_conf_rdm*mask_rdm, as_tuple=True)[0]
satisfied_indices = [indices_within[i] for i in ind_true.tolist()]

#find the rdm value of rdm_clip for the satisfied indices
rdm_clip_satisfied = torch.tensor([rdm_clip['layer4.2.relu3'][i[0], i[1]] for i in satisfied_indices])

mask_clip_most_dissimilar = rdm_clip_satisfied > np.quantile(rdm_clip['layer4.2.relu3'], 0.9)
#get the satisfied_indices for mask_clip_most_dissimilar
ind_true = torch.nonzero(mask_clip_most_dissimilar, as_tuple=True)[0]
most_dissimilar_satisfied_indices = [satisfied_indices[i] for i in ind_true.tolist()]

#plot images that correspond to the most dissimilar indices, first row the image for the first index of the turple, second row the image for the second index of the turple
#plot the images
def plot_images(indices, train_subset, label_names=None, save_path=None):
    #start new figure
    fig, axes = plt.subplots(2, len(indices), figsize=(20, 8))

    for i, index in enumerate(indices):
        # Top row images
        image = train_subset[index[0]][0]
        axes[0, i].imshow(image)
        axes[0, i].set_title(label_names[index[0]] + str(i))
        axes[0, i].axis('off')

        # Bottom row images
        image = train_subset[index[1]][0]
        axes[1, i].imshow(image)
        axes[1, i].set_title(label_names[index[1]])
        axes[1, i].axis('off')
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(os.getcwd() + "/Plots/" + save_path, format='png')
    plt.show()


# plot each 6 pairs, so that it start new figure and do not close the next one
for i in range(0, len(most_dissimilar_satisfied_indices), 6):
    plot_images(most_dissimilar_satisfied_indices[i:i+6], train_subset, label_names=label_names)
plt.close()

plot_images(most_dissimilar_satisfied_indices, train_subset, label_names=label_names)

plot_images([most_dissimilar_satisfied_indices[i] for i in [3, 9,  15, 13,  5, 4, 17]], train_subset, label_names=label_names, save_path="most_similarRN_most_dissimilarCLIP.png")



###now most similar for clip and most dissimilar for resnet
rdm_within, indices_within = collect_within_class_rdm_values(rdm_clip['layer4.2.relu3'], label_names)
#create the mask for only the min 10%  values of the rdm (most similrar)
mask_rdm = rdm_within < np.quantile(rdm_within, 0.15)

#find the indices that satisfy the mask_conf_rdm and mask_rdm
ind_true = torch.nonzero(mask_rdm, as_tuple=True)[0]
satisfied_indices = [indices_within[i] for i in ind_true.tolist()]

#find the rdm value of rdm_clip for the satisfied indices
rdm_res_satisfied = torch.tensor([rdm_resnet["layer4"][i[0], i[1]] for i in satisfied_indices])

mask_res_most_dissimilar = rdm_res_satisfied > np.quantile(rdm_resnet["layer4"], 0.85)
#get the satisfied_indices for mask_clip_most_dissimilar
ind_true = torch.nonzero(mask_res_most_dissimilar, as_tuple=True)[0]
most_dissimilar_satisfied_indices_res = [satisfied_indices[i] for i in ind_true.tolist()]



for i in range(0, len(most_dissimilar_satisfied_indices_res), 6):
    plot_images(most_dissimilar_satisfied_indices_res[i:i+6], train_subset, label_names=label_names)


plot_images([most_dissimilar_satisfied_indices_res[i] for i in [1, 20, 21,2,12,13,18]], train_subset, label_names=label_names, save_path="most_similarCLIP_most_dissimilarRN.png")