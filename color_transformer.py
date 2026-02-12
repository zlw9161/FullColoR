# Powered by Magic Leon Studio
# This script is used to transform the color space from full-color space to 3D printable color space
# 2025.06.13
# Update the color diostance calculation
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


def rgb_to_lab(rgb):
    # Normalize RGB values to [0, 1]
    rgb = rgb / 255.0
    # Convert to XYZ color space
    mask = rgb > 0.04045
    rgb[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
    rgb[~mask] = rgb[~mask] / 12.92
    rgb = rgb * 100
    
    x = rgb[..., 0] * 0.4124564 + rgb[..., 1] * 0.3575761 + rgb[..., 2] * 0.1804375
    y = rgb[..., 0] * 0.2126729 + rgb[..., 1] * 0.7151522 + rgb[..., 2] * 0.0721750
    z = rgb[..., 0] * 0.0193339 + rgb[..., 1] * 0.1191920 + rgb[..., 2] * 0.9503041
    
    # Convert to Lab color space
    x /= 95.047
    y /= 100.000
    z /= 108.883
    
    mask = x > 0.008856
    x[mask] = x[mask] ** (1/3)
    x[~mask] = (x[~mask] * 7.787) + (16 / 116)
    
    mask = y > 0.008856
    y[mask] = y[mask] ** (1/3)
    y[~mask] = (y[~mask] * 7.787) + (16 / 116)
    
    mask = z > 0.008856
    z[mask] = z[mask] ** (1/3)
    z[~mask] = (z[~mask] * 7.787) + (16 / 116)
    
    L = (116 * y) - 16
    a = 500 * (x - y)
    b = 200 * (y - z)
    
    lab = torch.stack([L, a, b], dim=-1)
    return lab


# mapping each pixel with the candidate colors
def pixel_top_match(img_data, color_list, dist='l2', k=4, hist_plt=False):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    img_tensor = torch.tensor(img_data, dtype=torch.float32, device=device)  # [H, W, C]
    H, W, C = img_tensor.shape
    N = len(color_list)

    clr_kernel = torch.zeros((N, 3), dtype=torch.float32, device=device)
    for c_idx in range(N):
        clr_kernel[c_idx] = torch.tensor(color_list[c_idx]['RGB'], dtype=torch.float32, device=device)

    print(f"\n##### Image tensor shape: {img_tensor.shape} #####")
    print(f"\n##### Color kernel dtype/device: {clr_kernel.dtype}/{clr_kernel.device} #####")

    if dist == 'inprod':
        print("\n##### Compute inner prod. between img_tensor and clr_kernel #####")
        img_tensor_flat = img_tensor.reshape(-1, C)  # [H*W, C]
        ic_dist = torch.matmul(img_tensor_flat, clr_kernel.t())  # [H*W, N]
        ic_dist = ic_dist.view(H, W, N)
        top_score, top_idx = torch.max(ic_dist, dim=2, keepdim=True)

    elif dist == 'l2':
        print("\n##### Compute L2 distance between img_tensor and clr_kernel #####")
        img_tensor_expanded = img_tensor.unsqueeze(2)  # [H, W, 1, C]
        clr_kernel_expanded = clr_kernel.unsqueeze(0).unsqueeze(0)  # [1, 1, N, C]
        ic_dist = torch.sqrt(torch.sum((img_tensor_expanded - clr_kernel_expanded) ** 2, dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'bt601':
        print("\n##### Compute weighted L2 distance between img_tensor and clr_kernel #####")
        img_tensor_expanded = img_tensor.unsqueeze(2)
        clr_kernel_expanded = clr_kernel.unsqueeze(0).unsqueeze(0)
        diff = img_tensor_expanded - clr_kernel_expanded
        weights = torch.tensor([0.299, 0.587, 0.114], dtype=diff.dtype, device=diff.device)
        ic_dist = torch.sqrt(torch.sum(weights * diff.pow(2), dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'bt709':
        print("\n##### Compute weighted L2 distance between img_tensor and clr_kernel #####")
        img_tensor_expanded = img_tensor.unsqueeze(2)
        clr_kernel_expanded = clr_kernel.unsqueeze(0).unsqueeze(0)
        diff = img_tensor_expanded - clr_kernel_expanded
        weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=diff.dtype, device=diff.device)
        ic_dist = torch.sqrt(torch.sum(weights * diff.pow(2), dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'bt2020':
        print("\n##### Compute weighted L2 distance between img_tensor and clr_kernel #####")
        img_tensor_expanded = img_tensor.unsqueeze(2)
        clr_kernel_expanded = clr_kernel.unsqueeze(0).unsqueeze(0)
        diff = img_tensor_expanded - clr_kernel_expanded
        weights = torch.tensor([0.2627, 0.6780, 0.0593], dtype=diff.dtype, device=diff.device)
        ic_dist = torch.sqrt(torch.sum(weights * diff.pow(2), dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'cie76':
        print("\n##### Compute CIE76 distance between img_tensor and clr_kernel #####")
        img_lab = rgb_to_lab(img_tensor)
        clr_lab = rgb_to_lab(clr_kernel)
        img_lab_expanded = img_lab.unsqueeze(2)
        clr_lab_expanded = clr_lab.unsqueeze(0).unsqueeze(0)
        ic_dist = torch.sqrt(torch.sum((img_lab_expanded - clr_lab_expanded) ** 2, dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'cie94':
        print("\n##### Compute CIE94 distance between img_tensor and clr_kernel #####")
        img_lab = rgb_to_lab(img_tensor)
        clr_lab = rgb_to_lab(clr_kernel)
        img_lab_expanded = img_lab.unsqueeze(2)
        clr_lab_expanded = clr_lab.unsqueeze(0).unsqueeze(0)
        L1, a1, b1 = img_lab_expanded.unbind(dim=-1)
        L2, a2, b2 = clr_lab_expanded.unbind(dim=-1)

        delta_L = L1 - L2
        delta_a = a1 - a2
        delta_b = b1 - b2

        k1 = 0.045
        k2 = 0.015

        cie94_dist = torch.sqrt(delta_L ** 2 + delta_a ** 2 + delta_b ** 2) / torch.sqrt((delta_L ** 2) + (k1 * delta_a ** 2) + (k2 * delta_b ** 2) + 1e-12)
        ic_dist = cie94_dist
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist in ('cie2000', 'ciede2000'):
        print(f"\n##### Compute {dist} distance between img_tensor and clr_kernel (simplified) #####")
        img_lab = rgb_to_lab(img_tensor)
        clr_lab = rgb_to_lab(clr_kernel)
        img_lab_expanded = img_lab.unsqueeze(2)
        clr_lab_expanded = clr_lab.unsqueeze(0).unsqueeze(0)
        delta = img_lab_expanded - clr_lab_expanded
        ic_dist = torch.sqrt(torch.sum(delta ** 2, dim=3))
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    elif dist == 'pop_hsv':
        print("\n##### Compute popular HSV distance between img_tensor and clr_kernel #####")
        # Convert img to HSV via PIL (work on CPU arrays)
        img_np = img_tensor.cpu().numpy().astype(np.uint8)
        img_hsv_np = np.array(Image.fromarray(img_np).convert('HSV'))
        img_hsv = torch.tensor(img_hsv_np, dtype=torch.float32, device=device)

        # Convert clr_kernel (N,3) to HSV by converting each color to a 1x1 image
        clr_np = clr_kernel.cpu().numpy().astype(np.uint8)
        clr_hsv_arr = np.zeros_like(clr_np)
        for i in range(clr_np.shape[0]):
            px = clr_np[i].reshape(1, 1, 3)
            clr_hsv_arr[i, :] = np.array(Image.fromarray(px).convert('HSV'))[0, 0]
        clr_hsv = torch.tensor(clr_hsv_arr, dtype=torch.float32, device=device)

        img_hsv_expanded = img_hsv.unsqueeze(2)
        clr_hsv_expanded = clr_hsv.unsqueeze(0).unsqueeze(0)
        delta_H = img_hsv_expanded[..., 0] - clr_hsv_expanded[..., 0]
        delta_S = img_hsv_expanded[..., 1] - clr_hsv_expanded[..., 1]
        delta_V = img_hsv_expanded[..., 2] - clr_hsv_expanded[..., 2]
        hsv_dist = torch.sqrt(delta_H ** 2 + delta_S ** 2 + delta_V ** 2)
        ic_dist = hsv_dist
        top_score, top_idx = torch.min(ic_dist, dim=2, keepdim=True)

    else:
        raise ValueError(f"Unsupported distance metric: {dist}")

    print(f"\n##### Compute histogram for pixel top matching results #####")
    # top_idx shape: [H, W, 1] -> flatten and compute histogram on CPU
    top_idx_flat = top_idx.view(-1).squeeze().cpu().long()
    if top_idx_flat.numel() == 0:
        hist = torch.zeros(N, dtype=torch.long)
    else:
        hist = torch.bincount(top_idx_flat, minlength=N)
    hist = hist.to(torch.float32)
    hist_val, clr_idx = torch.topk(hist, k)
    clr_ratio = hist_val / (H * W + 1e-12)
    for c in range(k):
        idx = int(clr_idx[c].item())
        print(f"\n##### Top-{c+1} color: {color_list[idx]['COLOR_NAME']} w/ ratio of {clr_ratio[c].item()*100:.4f}% from {color_list[idx]['COLOR_SOURCE']} #####")

    if hist_plt:
        plt.bar(range(N), hist.cpu().numpy(), align='center', color=['purple'])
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
        settings['blur_radius'] = config['Options'].getint('blur_radius', 0)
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
    if config['low_pass'] != 'None':
        print(f'##### Execute low pass filtering for input img #####')
        img_path = low_pass_func.low_pass_filter_image(input_path=img_path,
                                                       output_path=img_path.split('.')[0]+'_lowpass.jpg',
                                                       filter_type=config['low_pass'],
                                                       kernel_size=config['blur_radius'], # 25
                                                       sigma=0.5,
                                                       cutoff_freq=222,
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