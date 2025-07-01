import pandas as pd
import json
import sys

def read_config(config_file):
    """Read configuration file"""
    with open(config_file, 'r') as f:
        config = json.load(f)
    return config

def process_excel(excel_path, config):
    """Process Excel file and generate result dictionary"""
    result = {}
    all_entries = []
    excel = pd.ExcelFile(excel_path)
    
    # Get sheet names from configuration (preserve case)
    sheet_names = config.get('selected_sheets', excel.sheet_names)
    print("Selected sheets:", sheet_names)
    
    # Process each sheet
    for sheet_name in sheet_names:
        if sheet_name not in excel.sheet_names:
            print(f"Warning: Sheet '{sheet_name}' not found in Excel file")
            continue
        
        df = excel.parse(sheet_name)
        sheet_data = []
        
        # Directly use original column names (preserve casing)
        for index, row in df.siterrows():
            print(index)
            entry = {
                'COLOR_NAME': row['COLOR_NAME'],
                'RGB_HEX': row['RGB_HEX'],
                'R': row['R'],
                'G': row['G'],
                'B': row['B'],
                'COLOR_CHN': row['COLOR_CHN']
            }
            # Create RGB array from R/G/B values, preserve original keys
            entry['RGB'] = [entry['R'], entry['G'], entry['B']]
            sheet_data.append(entry)
        
        if config['local_mode']:
            result[sheet_name] = sheet_data
        all_entries.extend(sheet_data)
    
    # Handle global mode processing (preserve casing for keys)
    if config['global_mode']:
        seen_rgbs = set()
        global_entries = []
        for entry in all_entries:
            rgb_key = entry['RGB_HEX']
            if rgb_key not in seen_rgbs:
                seen_rgbs.add(rgb_key)
                global_entries.append(entry)
        result['GLOBAL_COLORS'] = global_entries  # Uppercase key as per original request
    return result

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python script.py <config_file>")
        sys.exit(1)
    
    config_file = sys.argv[1]
    config = read_config(config_file)
    
    # Validate required configuration fields
    required_fields = ['sheet_path', 'output_path', 'global_mode', 'local_mode']
    for field in required_fields:
        if field not in config:
            print(f"Error: Missing required field '{field}' in config file")
            sys.exit(1)
    
    try:
        print("Starting color data processing...")
        result = process_excel(config['sheet_path'], config)
        
        # Generate output file path
        output_file = f"{config['output_path']}/color_data.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        
        print(f"Processing completed successfully! Result saved to: {output_file}")
        print(f"Data structure includes {sum(len(v) for v in result.values())} entries in total")
    except Exception as e:
        print(f"An error occurred during processing: {str(e)}")
        sys.exit(1)