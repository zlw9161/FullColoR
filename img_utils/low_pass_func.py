import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from PIL import Image

def low_pass_filter_image(input_path, output_path, filter_type='gaussian', 
                         kernel_size=5, sigma=1.0, cutoff_freq=30, order=2, 
                         device='cpu'):
    """
    Apply low-pass filter to a color image and save the result.
    
    Args:
        input_path (str): Path to the input image file.
        output_path (str): Path to save the filtered image.
        filter_type (str): Type of low-pass filter to apply. 
                           Options: 'average', 'gaussian', 'ideal', 'butterworth'.
        kernel_size (int): Size of the filter kernel (for average and gaussian filters).
        sigma (float): Standard deviation for the Gaussian kernel.
        cutoff_freq (int): Cutoff frequency for frequency-domain filters.
        order (int): Order of the Butterworth filter.
        device (str): Device to use for computation ('cpu' or 'cuda').
    
    Returns:
        str: Path to the filtered image.
    """
    # Validate filter type
    valid_filters = ['average', 'gaussian', 'ideal', 'butterworth']
    if filter_type not in valid_filters:
        raise ValueError(f"Invalid filter type. Must be one of: {valid_filters}")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load image
    try:
        if input_path.lower().startswith(('http://', 'https://')):
            # Handle URL input (requires requests library)
            import requests
            from io import BytesIO
            response = requests.get(input_path)
            img = Image.open(BytesIO(response.content)).convert('RGB')
            img = np.array(img)
        else:
            # Handle file path input
            img = cv2.imread(input_path)
            if img is None:
                raise FileNotFoundError(f"Could not read image from path: {input_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to PyTorch tensor
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = x.to(device)
        
        # Apply filter based on the specified type
        if filter_type == 'average':
            filtered_img = _average_filter(x, kernel_size)
        elif filter_type == 'gaussian':
            filtered_img = _gaussian_filter(x, kernel_size, sigma)
        elif filter_type == 'ideal':
            filtered_img = _ideal_low_pass_filter(x, cutoff_freq)
        elif filter_type == 'butterworth':
            filtered_img = _butterworth_low_pass_filter(x, cutoff_freq, order)
        
        # Convert back to numpy array and save
        filtered_img = filtered_img.squeeze(0).cpu().clamp(0, 1) * 255
        filtered_img = filtered_img.permute(1, 2, 0).to(torch.uint8).numpy()
        filtered_img = cv2.cvtColor(filtered_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, filtered_img)
        
        return output_path
    
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def _average_filter(x, kernel_size):
    """Apply average filter using convolution"""
    kernel = torch.ones((3, 1, kernel_size, kernel_size), device=x.device)
    kernel /= (kernel_size * kernel_size)
    pad = kernel_size // 2
    return F.conv2d(x, kernel, padding=pad, groups=3)

def _gaussian_filter(x, kernel_size, sigma):
    """Apply Gaussian filter using convolution"""
    coords = torch.arange(kernel_size, device=x.device) - kernel_size // 2
    x_grid, y_grid = torch.meshgrid(coords, coords, indexing='ij')
    kernel = torch.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    kernel = kernel.expand(3, 1, kernel_size, kernel_size)
    pad = kernel_size // 2
    return F.conv2d(x, kernel, padding=pad, groups=3)

def _ideal_low_pass_filter(x, cutoff_freq):
    """Apply ideal low-pass filter in frequency domain"""
    result = []
    for c in range(x.shape[1]):
        fft = torch.fft.fft2(x[:, c, :, :])
        fft_shift = torch.fft.fftshift(fft)
        
        rows, cols = x.shape[2], x.shape[3]
        crow, ccol = rows // 2, cols // 2
        u, v = torch.meshgrid(torch.arange(rows, device=x.device), 
                             torch.arange(cols, device=x.device), indexing='ij')
        d = torch.sqrt((u - crow)**2 + (v - ccol)**2)
        mask = (d <= cutoff_freq).float()
        
        fft_shift_filtered = fft_shift * mask
        fft_ishift = torch.fft.ifftshift(fft_shift_filtered)
        img_back = torch.fft.ifft2(fft_ishift)
        img_back = torch.abs(img_back)
        result.append(img_back)
    
    return torch.stack(result, dim=1)

def _butterworth_low_pass_filter(x, cutoff_freq, order):
    """Apply Butterworth low-pass filter in frequency domain"""
    result = []
    for c in range(x.shape[1]):
        fft = torch.fft.fft2(x[:, c, :, :])
        fft_shift = torch.fft.fftshift(fft)
        
        rows, cols = x.shape[2], x.shape[3]
        crow, ccol = rows // 2, cols // 2
        u, v = torch.meshgrid(torch.arange(rows, device=x.device), 
                             torch.arange(cols, device=x.device), indexing='ij')
        d = torch.sqrt((u - crow)**2 + (v - ccol)**2)
        d = torch.max(d, torch.tensor(1e-10, device=x.device))  # Avoid division by zero
        h = 1 / (1 + (d / cutoff_freq)**(2 * order))
        
        fft_shift_filtered = fft_shift * h
        fft_ishift = torch.fft.ifftshift(fft_shift_filtered)
        img_back = torch.fft.ifft2(fft_ishift)
        img_back = torch.abs(img_back)
        result.append(img_back)
    
    return torch.stack(result, dim=1)

# Example usage
if __name__ == "__main__":
    # Download a sample image
    import requests
    from io import BytesIO
    
    try:
        url = 'https://picsum.photos/id/237/800/600'
        response = requests.get(url)
        with open('sample.jpg', 'wb') as f:
            f.write(response.content)
        
        # Apply different filters
        filters = ['average', 'gaussian', 'ideal', 'butterworth']
        for filter_type in filters:
            output_path = f'sample_{filter_type}.jpg'
            result = low_pass_filter_image(
                input_path='sample.jpg',
                output_path=output_path,
                filter_type=filter_type,
                kernel_size=3,
                sigma=1.0,
                cutoff_freq=10,
                order=2,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            if result:
                print(f"Filtered image saved to: {result}")
            else:
                print(f"Failed to apply {filter_type} filter.")
                
    except Exception as e:
        print(f"Example failed: {e}")
        print("Please ensure you have internet connection to download the sample image.")