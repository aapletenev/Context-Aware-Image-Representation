#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  9 11:44:24 2023

@author: salvernaz
"""
from functions import load_CORnet_model, plot_keywords, quick_current_analysis, plot_keywords
from stimuli import generate_white_noise_image, get_images_from_directory
from responses import get_activations
import numpy as np 
import pickle
import concurrent.futures
import os
from model_adjustments import permute_model_params
def save_activations(keys, activations_list, response_type, start_idx, end_idx):
    for i in range(len(keys)):
        key = keys[i]
        layer_activations = activations_list[i]
        filepath = "/scratch/rhaefne2_lab/spontaneous_activity_project/responses/cornetz_shuffled/" + response_type + "/" + key + "/"
        os.makedirs(filepath, exist_ok=True)
        filename = str(start_idx) + "_" + str(end_idx)
        np.save(filepath + filename, layer_activations)
def get_nxt_list(activations):
    keys = ["V1", "V2", "V4", "IT"]
    activations_list = []
    for key in keys:
        layer_record = {}
        #First turn into NxT matrix
        layer_activations= activations[key]
        layer_activations = convert_to_nxt_matrix(layer_activations)
        activations_list.append(layer_activations)
    return keys, activations_list
        
def convert_to_nxt_matrix(activations):
    activations = np.asarray(activations)
    shape = activations.shape
    #print(shape)
    activations = activations.reshape((shape[0], shape[1] * shape[2] * shape[3])).T
    return activations
        
def generate_and_save_responses(model, start_idx, end_idx):
    imagenet_images = get_images_from_directory(image_path="../imagenet_test/ILSVRC2012_img_test_v10102019/test/", 
                                                image_label_path="../imagenet_images/imagenet_class_index.json", 
                                                n_subset=0, start_n = start_idx, end_n = end_idx, n_repeats=1, pixel_noise_variance=0)
    evoked_activations, _, _, _ = get_activations(images=imagenet_images, params=None,
                                                     model=model,
                                                     path_output=None, file_output_add=None,
                                                     desired_model_layers=["V1", "V2", "V4", "IT","decoder"],
                                                     add_weight_noise=False, weight_variance=0.01,
                                                     noise_type="Gamma",
                                                     task_mask=None, batch_size=10000,
                                                     ACTIVATIONS=True,
                                                     save_activations=False,
                                                     save_params=False, save_output=False,
                                                     save_weights=False)
    del imagenet_images
    keys, activations_list = get_nxt_list(evoked_activations)
    del evoked_activations
    save_activations(keys, activations_list, "evoked", start_idx, end_idx)
    del activations_list
    
    white_noise_images = generate_white_noise_image(image_width=224, n_images=end_idx - start_idx, means=[0.485, 0.456, 0.406],
                                            stds=[0.229, 0.224, 0.225])
    spontaneous_activations, _, _, _ = get_activations(images=white_noise_images, params=None,
                                                     model=model,
                                                     path_output=None, file_output_add=None,
                                                     desired_model_layers=["V1", "V2", "V4", "IT","decoder"],
                                                     add_weight_noise=False, weight_variance=0.01,
                                                     noise_type="Gamma",
                                                     task_mask=None, batch_size=10000,
                                                     ACTIVATIONS=True,
                                                     save_activations=False,
                                                     save_params=False, save_output=False,
                                                     save_weights=False)
    
    del white_noise_images
    keys, activations_list = get_nxt_list(spontaneous_activations)
    del spontaneous_activations
    save_activations(keys, activations_list, "spontaneous", start_idx, end_idx)
    del activations_list
    return True
        
if __name__ == "__main__":
    cornetz_model = permute_model_params(load_CORnet_model(model_path="../model_weights/", model_type="cornet_z", pretrained=True))
    start_idxs = np.arange(100) * 1000
    for start_idx in start_idxs:
        end_idx = start_idx + 1000
        with concurrent.futures.ProcessPoolExecutor(max_workers = 1) as executor:
            result = executor.submit(generate_and_save_responses, cornetz_model, start_idx, end_idx).result()