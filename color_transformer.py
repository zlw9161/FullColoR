# Powered by Magic Leon Studio
# This script is used to transform the color space from full-color space to 3D printable color space
# 2025.06.13
import pandas as pd
import json
import os
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import argparse
import configparser
from img_utils import low_pass_func

# generate global color dict and save the color dict as json file
def gen_color_json(sheet_path):
    sheet_file = pd.ExcelFile(sheet_path)
    sheet_names = sheet_file.sheet_names
    all_sheets_data = {}
    for sn in sheet_names:
        df = sheet_file.parse(sn)
        data_dict = df.to_dict(orient='records')
        all_sheets_data[sn] = data_dict
    json_path = './color_sheet.json'
    with open(json_path, 'w') as json_file:
        json.dump(all_sheets_data, json_file, indent=4)
    return all_sheets_data


# get candidate color dict
def get_candidate_colors(json_path, sheet_path, sheets_selected, list_mode=True):
    if not os.path.exists(json_path):
        print(f"  Warning: color json file not found, try to load from color_sheet.")
        color_dict = gen_color_json(sheet_path)
    else:
        print(f"  Directly load color dict from color json file.")
        with open(json_path, 'r') as file:
            color_dict = json.load(file)    
    candidate_dict = {}
    ss_list = []
    for ss in sheets_selected:
        try:
            print("\n===== Reading colors from", ss, " =====")
            candidate_dict[ss] = color_dict[ss]
            ss_list.append(ss)
        except Exception as e:
            print(f"\n===== Reading failed, try to pass", ss, " =====")
            pass
    if list_mode:
        print(f"\n===== Getting candidate color list =====")
        candidate_list = []
        for ss in ss_list:
            for item in candidate_dict[ss]:
                dict_temp = {}
                print(item)
                dict_temp['COLOR_NAME'] = item['COLOR_NAME']
                dict_temp['RGB_HEX'] = item['RGB_HEX']
                dict_temp['RGB'] = [item['R'], item['G'], item['B']]
                dict_temp['COLOR_SOURCE'] = ss
                candidate_list.append(dict_temp)
        return candidate_list, candidate_dict
    else:
        return candidate_dict


# load img_data from img file, dim is [h, w, c]
def load_img_data(img_path):
    with Image.open(img_path) as img:
        # Convert RGBA to RGB by removing alpha channel
        print(f"\n===== Image Mode: {img.mode} =====") 
        if img.mode != 'RGB':
            print("\n===== Transform mode to RGB =====")
            img = img.convert('RGB')
            img_data = np.array(img)
        else:
            print("\n===== Load RGB img data =====")
            img_data = np.array(img)
    return img_data


# mapping each pixel with the candidate colors
def pixel_top_match(img_data, color_list, dist='l2', k=4, hist_plt=False):
    # move img_data and color_list to cuda tensor
    img_tensor = torch.tensor(img_data, dtype=torch.int16).cuda()
    clr_kernel = torch.zeros((len(color_list), 3), dtype=torch.int16)
    for c_idx in range(len(color_list)):
        clr_kernel[c_idx] = torch.Tensor(color_list[c_idx]['RGB'])
    clr_kernel = clr_kernel.cuda()

    print(f"\n##### Image tensor shape: {img_tensor.shape} #####")
    H, W, C = img_tensor.shape
    N, _ = clr_kernel.shape
    print(f"\n##### Color kernel dtype: {clr_kernel.dtype} #####")
    if dist == 'inprod':
        print("\n##### Compute inner prod. between img_tensor and clr_kernel #####")
        # rehape img_tensor as (H*W, C)
        img_tensor_flat = torch.tensor(img_tensor.reshape(-1, C), dtype=torch.float32)
        ic_dist = torch.matmul(img_tensor_flat, torch.tensor(clr_kernel.t(), dtype=torch.float32))
        ic_dist = ic_dist.view(H, W, N)
        print(ic_dist.shape)
        top_score, top_idx = torch.max(ic_dist, dim=2, keepdim=True)

    elif dist == 'l2':
        print("\n##### Compute L2 distance between img_tensor and clr_kernel #####")
        # Expand img_tensor as (H, W, 1, C)
        img_tensor_expanded = torch.tensor(img_tensor.unsqueeze(2), dtype=torch.float32)
        # Expand clr_kernel as (1, 1, N, C)
        clr_kernel_expanded = torch.tensor(clr_kernel.unsqueeze(0).unsqueeze(0), dtype=torch.float32)
        # l2 dist: sqrt(sum((x - y)^2))
        ic_dist = torch.sqrt(torch.sum(torch.pow(img_tensor_expanded - clr_kernel_expanded, 2), dim=3))
        # top color slection
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)
    
    # Calculate the histogram
    # created tensor
    print(f"\n##### Compute histogram for pixel top matching results #####")
    bins = N
    hist = torch.histc(top_idx, bins, min=0, max=N-1)
    hist_val, clr_idx = torch.topk(hist, k)
    clr_ratio = hist_val / (H * W)
    for c in range(k):
        print(f"\n##### Top-{c+1} color: {color_list[clr_idx[c]]['COLOR_NAME']} w/ ratio of {clr_ratio[c]*100}% from {color_list[clr_idx[c]]['COLOR_SOURCE']}#####")

    if hist_plt:
        # Visualize above calculated histogram 
        # as bar diagram
        plt.bar(range(bins), hist.cpu(), align='center', color=['purple'])
        plt.xlabel('Top color idx')
        plt.ylabel('Frequency')
        plt.show()
    
    return clr_idx, img_tensor
    
def color_trans_inplace(clr_idx, img_tensor, color_list):
    print(f"\n##### Transform color in place #####")
    H, W, C = img_tensor.shape
    K = clr_idx.shape[0]
    trans_mask = torch.ones((H, W, C), dtype=torch.float32).cuda()
    trans_clr = torch.zeros((K, C), dtype=torch.float32).cuda()
    for k in range(K):
        trans_clr[k] = torch.tensor(color_list[clr_idx[k]]['RGB'], dtype=torch.float32)
        print(trans_clr[k])
    trans_clr = trans_clr.unsqueeze(0).unsqueeze(0) # [1, 1, K, C]
    # img_tensor_ = img_tensor.unsqueeze(2) # [H, W, 1, C]
    # cosine similarity
    # similarity = F.cosine_similarity(torch.tensor(img_tensor.cpu(), dtype=torch.float32), 
    #                                  torch.tensor(trans_clr, dtype=torch.float32), dim=-1)
    # _, trans_idx = torch.max(similarity, dim=2, keepdim=True) # [H, W, 1]
    dist = torch.sqrt(torch.sum(torch.pow(img_tensor.unsqueeze(2) - trans_clr, 2), dim=3))
    _, trans_idx = torch.min(dist, dim=2, keepdim=True) # [H, W, 1]
    trans_mask = trans_mask.unsqueeze(2) * trans_clr # [H, W, K, C]
    # for h in range(H):
    #     for w in range(W):
    #         img_tensor[h][w] = trans_mask[h][w][trans_idx[h][w]]
    
    h_idx = torch.arange(H, device=img_tensor.device).view(H, 1, 1)
    w_idx = torch.arange(W, device=img_tensor.device).view(1, W, 1)
    h_idx = h_idx.expand(H, W, 1)
    w_idx = w_idx.expand(H, W, 1)
    print(trans_idx.shape)
    img_tensor = trans_mask[h_idx, w_idx, trans_idx]
    return torch.tensor(img_tensor, dtype=torch.uint8).view(H, W, C)


def read_config(config_path):
    """Read configuration from an INI file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    config = configparser.ConfigParser()
    config.read(config_path)
    
    settings = {}
    if 'Paths' in config:
        settings['img_path'] = config['Paths'].get('img_path')
        settings['json_path'] = config['Paths'].get('json_path')
        settings['out_path'] = config['Paths'].get('out_path')
        settings['sheet_path'] = config['Paths'].get('sheet_path')
    
    if 'Options' in config:
        # settings['sheets_selected'] = config['Options'].__getitem__('sheets_selected', ['pla_basic_bambu', 'pla_metal_bambu', 'pla_matte_bambu'])
        settings['sheets_selected'] = eval(config.get('Options', 'sheets_selected'))
        settings['low_pass'] = config['Options'].get('low_pass')
        settings['distance'] = config['Options'].get('distance', 'l2')
        settings['top_k'] = config['Options'].getint('top_k', 4)
        settings['histogram_plot'] = config['Options'].getboolean('histogram_plot', False)

    
    required_params = ['img_path', 'sheet_path', 'out_path']
    for param in required_params:
        if param not in settings or not settings[param]:
            raise ValueError(f"Missing required parameter in config: {param}")
    
    print(f"Configuration loaded from: {config_path}")
    return settings


def main():
    """
    Main function to process color_transformer.
    """
    parser = argparse.ArgumentParser(description='Transform colors w/ specified colors for Magic Color Relief')
    parser.add_argument('--config', required=True, help='Configuration file path')
    args = parser.parse_args()
    
    config = read_config(args.config)

    if not config:
        print("Aborting due to configuration error")
        return
    
    img_path = config['img_path']
    out_path = config['out_path']
    color_list, _ = get_candidate_colors(json_path=config['json_path'],
                                         sheet_path=config['sheet_path'], 
                                         sheets_selected=config['sheets_selected'])
    if config['low_pass'] != None:
        print(f'##### Execute low pass filtering for input img #####')
        img_path = low_pass_func.low_pass_filter_image(input_path=img_path,
                                                       output_path=img_path.split('.')[0]+'_lowpass.jpg',
                                                       filter_type=config['low_pass'],
                                                       kernel_size=25,
                                                       sigma=1,
                                                       cutoff_freq=180,
                                                       order=1,
                                                       device='cuda' if torch.cuda.is_available() else 'cpu')
    img_data = load_img_data(img_path)
    clr_idx, img_tensor = pixel_top_match(img_data, 
                                          color_list, 
                                          dist=config['distance'], 
                                          k=config['top_k'],
                                          hist_plt=config['histogram_plot'])
    trans_img = color_trans_inplace(clr_idx, img_tensor, color_list)
    trans_img = trans_img.cpu().numpy()
    save_img = Image.fromarray(trans_img)

    save_img.save(out_path, "JPEG")
    print(f"the transformed image is saving at : {out_path}")

if __name__ == "__main__":
    main()