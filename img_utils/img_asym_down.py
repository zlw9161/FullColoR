import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

def asymmetric_downsampling(image_path, num_blocks, max_angle, use_gpu=True, display=False, save_res=True):
    """
    Perform symmetric nonlinear downsampling on RGB channels of an image using PyTorch.
    
    Args:
        image_path (str): Path to the input image.
        num_blocks (int): Number of blocks per side.
        max_angle (float): Maximum angle (degrees) controlling downsampling factor.
        use_gpu (bool): Whether to use GPU acceleration.
    
    Returns:
        PIL.Image: Processed RGB image after downsampling.
    """
    try:
        # Open image and convert to RGB
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)
        height, width, _ = img_array.shape
        
        # Convert image to tensor and move to device
        device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float().to(device)[:3]  # [3, H, W]
        
        # Calculate block width and initialize result tensor
        total_blocks = 2 * num_blocks
        block_width = width // total_blocks
        
        # Initialize result with reduced width
        total_result_width = 0
        block_start_indices = []
        block_result_widths = []
        
        # Precompute block parameters
        for i in range(total_blocks):
            # Determine if block is on left or right
            side = -1 if i < num_blocks else 1
            m = i if side == -1 else i - num_blocks
            
            # Calculate downsampling factor
            if side == -1:
                sampling_factor = np.cos(np.radians(max_angle) / num_blocks * (num_blocks - m))
            elif side == 1:
                sampling_factor = np.cos(np.radians(max_angle) / num_blocks * (m + 1))
            
            # Calculate block's original and result width
            original_width = block_width
            if i == total_blocks - 1:  # last block might be larger due to integer division
                original_width = width - (total_blocks - 1) * block_width
                
            new_width = max(1, int(np.round(original_width * sampling_factor)))
            
            # Store parameters
            block_start_indices.append(i * block_width)
            block_result_widths.append(new_width)
            total_result_width += new_width
            # print(m, i*block_width, new_width, sampling_factor)
        
        # Create result tensor with reduced width
        result_tensor = torch.zeros(3, height, total_result_width, device=device)
        
        # Process each block
        current_result_pos = 0
        with tqdm(total=total_blocks, desc="Processing blocks") as pbar:
            for i in range(total_blocks):
                start_idx = block_start_indices[i]
                original_width = block_width
                if i == total_blocks - 1:
                    original_width = width - (total_blocks - 1) * block_width
                
                end_idx = start_idx + original_width
                new_width = block_result_widths[i]
                
                # Extract block and resize
                block = img_tensor[:, :, start_idx:end_idx].unsqueeze(0)  # [1, 3, H, W]
                resized_block = F.interpolate(
                    block, size=(height, new_width), mode='bilinear', align_corners=False
                ).squeeze(0)  # [3, H, new_W]
                
                # Place into result tensor
                result_tensor[:, :, current_result_pos:current_result_pos+new_width] = resized_block
                current_result_pos += new_width
                
                pbar.update(1)
        
        # Convert result to numpy array and PIL Image
        result_array = result_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        result_pil = Image.fromarray(result_array, 'RGB')
        
        # Display original and processed images
        if display:
            plt.figure(figsize=(12, 6))
            plt.subplot(121)
            plt.title('Original Image')
            plt.imshow(img)
            plt.axis('off')
            
            plt.subplot(122)
            plt.title(f'Processed Image ({result_pil.width}x{result_pil.height})')
            plt.imshow(result_pil)
            plt.axis('off')
            
            plt.tight_layout()
            plt.show()
        if save_res:
            result_pil.save(image_path.split('.')[0] + '_down.' + image_path.split('.')[1])
            print(f"Processed image saved as {image_path.split('.')[0] + '_down.' + image_path.split('.')[1]} ({result_pil.width}x{result_pil.height})")
        
        return result_pil
    
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

# Example usage
if __name__ == "__main__":
    image_path = "c:/Users/lwzha/Desktop/WorkSpace/Projects/MagicLeon/Proj_Docs/KSPlan/relief_test/temple_heaven/temple_heaven_imagen_opt2_3_mt.png"
    num_blocks = 256
    max_angle = 45
    use_gpu = True
    display = False
    
    result = asymmetric_downsampling(image_path, num_blocks, max_angle, use_gpu, display)
    

