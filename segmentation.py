import os

os.chdir('Biomedparse')
print(os.getcwd())

from PIL import Image
import torch
import argparse
import numpy as np
import sys
sys.path.append("home/kriba1/Biomedparse")
from Biomedparse.modeling.BaseModel import BaseModel
from Biomedparse.modeling import build_model
from Biomedparse.utilities.distributed import init_distributed # changed from utils
from Biomedparse.utilities.arguments import load_opt_from_config_files
from Biomedparse.utilities.constants import BIOMED_CLASSES
from Biomedparse.inference_utils.inference import interactive_infer_image
import cv2
import scipy.io
import matplotlib.pyplot as plt
import datetime
import scipy.signal as signal
import json
import h5py

conf_files = "configs/biomedparse_inference.yaml"
opt = load_opt_from_config_files([conf_files])
opt = init_distributed(opt)

model_file= "biomedparse_v1.pt"

model=BaseModel(opt,build_model(opt)).from_pretrained(model_file).eval().cuda()
with torch.no_grad():
    model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"], is_eval=True)

video_path= f'../Tutored_research_project_MSC/ultrahang_video/p0001_1-2023_02_27_12h53m58s.mp4'
mat=scipy.io.loadmat('../Tutored_research_project_MSC/ultrahang_video/FBM_timing_p0001_1.mat')

video_basename = os.path.basename(video_path)
video_name_without_ext = os.path.splitext(video_basename)[0]
contrast_save_filename = f'{video_name_without_ext}_contrast_change.json'
masks_save_filename = f'{video_name_without_ext}_masks.h5'
base_result_dir = os.path.join(os.path.dirname(os.path.dirname(video_path)), "analysis_results") 
os.makedirs(base_result_dir, exist_ok=True) # Ensure the directory exists
contrast_save_path = os.path.join(base_result_dir, contrast_save_filename)
masks_save_path = os.path.join(base_result_dir, masks_save_filename)

fbm_data = mat['FBM_timing_p0001_1'][0][0]

time_data = fbm_data[:, 0]
measurement_data = fbm_data[:, 1]

plt.figure(figsize=(12, 6))
plt.plot(time_data, measurement_data)
plt.xlabel('Time (seconds)')
plt.ylabel('Measurement')
plt.title('Data from FBM_timing_p0001_1.mat')
plt.grid(True)
#plt.show()
timestamp= datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
plt.savefig(f"Annotated_data_{timestamp}.png")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
else:
    ret, frame = cap.read()

    if ret:
        # Crop the image
        #frame = frame[70:, :, :]

        # Display the frame (optional)
        # cv2_imshow(frame) # Use cv2_imshow in Colab

        # You now have the first frame in the 'frame' variable
        print("Frame read successfully.")
        print("Frame shape:", frame.shape)
    else:
        print("Error: Could not read frame.")

    # Release the video capture object
    cap.release()

# Create a temporary directory to store extracted frames
temp_video_dir = "../Tutored_research_project_MSC/temp_video_frames"
os.makedirs(temp_video_dir, exist_ok=True)

is_calculated = False
if os.path.exists(contrast_save_path) and os.path.exists(masks_save_path):
    print(f"Loading existing contrast JSON from: {contrast_save_path}")
    print(f"Loading existing masks HDF5 from: {masks_save_path}")
    try:
        with open(contrast_save_path, 'r') as f:
            contrast_change = json.load(f)
        # restore 'Infinity' strings to float('inf')
        contrast_change = [(float('inf') if c == 'Infinity' else c) for c in contrast_change]
        # open HDF5 and do a quick sanity check (do not load entire dataset)
        with h5py.File(masks_save_path, 'r') as hf:
            if 'masks' not in hf:
                raise RuntimeError("HDF5 file does not contain 'masks' dataset.")
            masks_dset = hf['masks']
            print("Masks dataset shape:", masks_dset.shape, "dtype:", masks_dset.dtype)
        is_calculated = True
        print("Loaded existing analysis data - skipping calculation.")
    except Exception as e:
        print("Error loading saved analysis (will recalculate):", e)
        is_calculated = False
else:
    print("Saved contrast or masks not found - starting calculation.")
    is_calculated = False


if not is_calculated:
    # Extract frames from the video
    # This must run to get frame_count and frame_names, unless frames are guaranteed to be present.
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cropped_frame=frame[50:350,140:465]

        frame_filename = os.path.join(temp_video_dir, f"{frame_count:05d}.jpg")
        cv2.imwrite(frame_filename, cropped_frame)
        frame_count += 1
    cap.release()
    
    print(f"Extracted {frame_count} frames to {temp_video_dir}")

    # Sanity: must have at least one frame
    if frame_count == 0:
        raise RuntimeError("No frames extracted - aborting.")

    print(f"Extracted {frame_count} frames.")

    # Update video_dir to the temporary directory
    video_dir = temp_video_dir

    
    # scan all the JPEG frame names in this directory
    
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    
    sample_img = Image.open(os.path.join(video_dir, frame_names[0])).convert('RGB')
    prompts = ['lung']
    sample_pred = interactive_infer_image(model, sample_img, prompts)
    sample_mask = np.array(sample_pred[0])   # HxW float [0..1]
    H, W = sample_mask.shape
    print("Detected mask shape (H,W):", (H, W))


    # Calculating contrast change and masks
    contrast_change = []
    #masks = [] # Re-initialize for calculation
    
    comp = 'lzf'   # or 'gzip'
    with h5py.File(masks_save_path, 'w') as hf:
        masks_dset = hf.create_dataset(
            'masks',
            shape=(frame_count, H, W),
            dtype='uint8',
            chunks=(1, H, W),
            compression=comp
        )

        # Now iterate frames, infer, compute contrast, write mask per-frame
        for i, fname in enumerate(frame_names):
            img = Image.open(os.path.join(video_dir, fname)).convert('RGB')
            pred_mask = interactive_infer_image(model, img, prompts)
            mask_to_display = np.array(pred_mask[0])   # HxW floats

            # Convert to binary uint8 mask and write into HDF5 dataset
            bin_mask = (mask_to_display > 0.01).astype(np.uint8)
            masks_dset[i, :, :] = bin_mask  # write single frame chunk

            # Compute contrast using grayscale sums (no big temporary arrays)
            image_np = np.array(img)   # RGB uint8 HxW3
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
            m_bool = bin_mask.astype(bool)
            inside_sum = (gray * m_bool).sum()
            inside_count = m_bool.sum()
            outside_sum = (gray * (~m_bool)).sum()
            outside_count = (~m_bool).sum()
            inside_mean = inside_sum / (inside_count + 1e-8)
            outside_mean = outside_sum / (outside_count + 1e-8)
            contrast_ratio = inside_mean / (outside_mean + 1e-8)
            contrast_change.append(contrast_ratio)

            # Periodically flush to reduce risk of data loss if job is killed
            if i % 200 == 0:
                hf.flush()

            if i % 50 == 0:
                print(f"Processed frame {i}/{frame_count} - contrast {contrast_ratio:.4f}")

        # final flush & close (context manager handles close)
        hf.flush()


    print("Contrast change calculation complete.")

    # Saving Calculated Data    
    # 1. Save Contrast Data (JSON)
    # Convert 'inf' to string for JSON
    data_to_save = [
        ('Infinity' if c == float('inf') else c) for c in contrast_change
    ]
    try:
        with open(contrast_save_path, 'w') as f:
            json.dump(data_to_save, f)
        print(f" Contrast change data saved to: {contrast_save_path}")
    except Exception as e:
        print(f" Error saving contrast data: {e}")

    '''
    # 2. Save Masks Data (Numpy)
    try:
        # Convert list of arrays to a single NumPy array object (use allow_pickle=True when loading)
        np.save(masks_save_path, np.array(masks, dtype=object))
        print(f" Masks data saved to: {masks_save_path}")
    except Exception as e:
        print(f" Error saving masks data: {e}")
    '''
    h5f = h5py.File(masks_save_path, 'r')
    masks_dset = h5f['masks']   # shape (N, H, W), dtype uint8 (0/1)

    N_frames = masks_dset.shape[0]
    print("Masks dataset:", masks_dset.shape, masks_dset.dtype)



filtered=signal.butter(4,0.5,'low',fs=20,output='sos')
filtered_contrast=signal.sosfilt(filtered,contrast_change[440:])

plt.figure(figsize=(18, 6))
plt.plot(filtered_contrast)
#plt.plot(contrast_change)
plt.xlabel('Time (frames)')
plt.ylabel('Contrast Change')
#plt.ylim(-2,7)
plt.title('Contrast Change Over Time')

# Determine the index of the last processed frame
last_processed_frame_index = len(contrast_change) - 1

# Filter time_data to only include times before or at the last processed frame time
frame_rate = 20
filtered_time_data = [t for t in time_data if int(t * frame_rate) <= last_processed_frame_index]

# Add vertical lines for each time in the filtered time_data
for t in filtered_time_data:
    # Convert time in seconds to frame index
    frame_index = int((t-22)*frame_rate)
    plt.axvline(x=frame_index, color='r', linestyle='--', linewidth=1) # Plot vertical line at the frame index

#plt.show()
timestamp=datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
plt.savefig(f"Contrast_and_annotated{timestamp}.png")

#peaks, _ = find_peaks(filtered_contrast, height=0.75, distance=30)
peaks, properties = signal.find_peaks(contrast_change, height=2.5, distance=30)

print("Detected peak indices:", peaks)
# Access the peak heights
peak_heights = properties['peak_heights']

frame_rate = 20

# Convert peak indices to time in seconds
peak_times = [peak_index / frame_rate for peak_index in peaks]

distances = []
for peak_time in peak_times:
    if peak_time<time_data[0] or peak_time>time_data[-1]:
      continue
    # Find the absolute difference between the current peak time and all mat file times
    diffs = np.abs(time_data - peak_time)
    # Find the minimum difference
    min_diff = np.min(diffs)
    distances.append(min_diff)

# Print the distances
print("Minimum distance between each detected peak time and the closest .mat file time:")
for i, dist in enumerate(distances):
    print(f"Peak {i+1}: {dist:.4f} seconds")

# You can also calculate the average distance
average_distance = np.mean(distances)
print(f"\nAverage minimum distance: {average_distance:.4f} seconds")

plt.figure(figsize=(18, 6))
plt.plot(filtered_contrast, label='Filtered Contrast Change')

# Plot all detected peaks
peaks=peaks-440
peaks=peaks[(peaks>=0)&(peaks<len(filtered_contrast))]
plt.plot(peaks,  filtered_contrast[peaks], "x", label='All Detected Peaks', color='orange')

# Identify and plot peaks with a distance > 1 second to the nearest .mat file time
peaks_large_distance = [peaks[i] for i, dist in enumerate(distances) if dist > 1]
if peaks_large_distance:
    peaks_large_distance_seconds = np.array(peaks_large_distance)
    plt.plot(peaks_large_distance_seconds,
             filtered_contrast[peaks_large_distance],
             "o", label='Peaks with > 1s Distance to MAT Time', color='red')

plt.xlabel('Time (seconds)')
plt.ylabel('Contrast Change')
plt.title('Contrast Change Over Time with Peaks')
plt.legend()
plt.grid(True)
#plt.show()
timestamp=datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
plt.savefig(f"Contrast_and_peaks_{timestamp}.png")

episodes = []
current_episode = []

for i in range(1, len(peaks)):
    if peaks[i] - peaks[i-1] <= 60:
        if not current_episode:
            current_episode.append(peaks[i-1])
        current_episode.append(peaks[i])
    else:
        if current_episode:
            episodes.append(current_episode)
        current_episode = []

# Add the last episode if it exists
if current_episode:
    episodes.append(current_episode)

print("Identified episodes (frame indices):")
print(episodes)

# Convert episode peak indices to time in seconds
episode_times = []
for episode in episodes:
    episode_times.append([peak_index / frame_rate for peak_index in episode])

# Calculate episode time ranges (start and end times)
episode_time_ranges = []

# Create a figure and axes for the plot
plt.figure(figsize=(18, 6))

for episode_time_list in episode_times:
    if episode_time_list:
        start_time = episode_time_list[0]
        end_time = episode_time_list[-1]
        episode_time_ranges.append((start_time, end_time))

# Print the episode time ranges
print("Identified episode time ranges (start time, end time in seconds):")
print(episode_time_ranges)


# Plot the filtered_contrast data against the frame indices
plt.plot(filtered_contrast, label='Filtered Contrast Change')

# Iterate through the episode time ranges and highlight them
for start_time, end_time in episode_time_ranges:
    # Calculate the corresponding start and end frame indices
    start_frame_index = int(start_time*frame_rate)
    end_frame_index = int(end_time*frame_rate)

    # Use axvspan to draw a shaded vertical region
    plt.axvspan(start_frame_index, end_frame_index, color='yellow', alpha=0.3, label='Identified Episode')

# Add labels and title
plt.xlabel('Frame Index')
plt.ylabel('Filtered Contrast Change')
plt.title('Filtered Contrast Change with Identified Episodes')

# Add legend and grid
# To avoid multiple legend entries for 'Identified Episode', we get unique labels
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys())

plt.grid(True)

# Display the plot
#plt.show()
timestamp=datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
plt.savefig(f"Contrast_and_episodes_{timestamp}.png")

print("Detected peak times (seconds):", peak_times)

# Compare with the time data from the .mat file
# You can visually compare the two lists or perform a more rigorous comparison
print("\nTime data from .mat file (first 100 values):", time_data[:100].tolist()) # Print only the first 100 for brevity

import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(12, 6))
plt.plot(time_data, np.ones_like(time_data) * 0, 'x', label='MAT File Time') # Plot MAT file times as markers at y=0
plt.plot(peak_times, np.ones_like(peak_times) * 1, 'o', label='Detected Peak Times') # Plot detected peak times as markers at y=1

plt.xlabel('Time (seconds)')
plt.yticks([0, 1], ['MAT File Time', 'Detected Peak Times']) # Label the y-axis ticks
plt.title('Comparison of MAT File Time and Detected Peak Times') # Updated title
plt.legend()
plt.grid(True)

# Set the x-axis limits
min_x = min(time_data) - 1 if time_data.size > 0 else 0
max_x = max(peak_times) + 1 if peak_times else 1
plt.xlim(min_x, max_x)

#plt.show()

print(f"\nAverage minimum distance: {average_distance:.4f} seconds") # Print the average distance separately

cap = cv2.VideoCapture(video_path)

annotated_frames_dir = "../Tutored_research_project_MSC/annotated_frames"
os.makedirs(annotated_frames_dir, exist_ok=True)
outline_color = (0, 255, 0)
outline_thickness = 2
mask_threshold = 0.5


frame_names = [
  p for p in os.listdir(temp_video_dir)
  if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
]
frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

for i in range(len(frame_names)):
  current_frame_index = i
  print(f"Processing frame {current_frame_index}")
  frame_path = os.path.join(temp_video_dir, frame_names[current_frame_index])
  current_image = Image.open(frame_path).convert('RGB')
  current_frame_np = np.array(current_image)
  is_peak_or_after = False
  if current_frame_index in peaks:
    is_peak_or_after = True
  else:
    for peak_index in peaks:
      if peak_index < current_frame_index <= peak_index + 5:
        is_peak_or_after = True
        break
      if is_peak_or_after:
        #prompts = ['lung']
        bin_mask = masks_dset[frame_idx]   # shape H,W
        # convert to 0..255 uint8 for contours
        mask_255 = (bin_mask.astype(np.uint8) * 255)
        # find contours (OpenCV expects single-channel uint8)
        contours, _ = cv2.findContours(mask_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # draw contours on copy of frame
        annotated = frame_bgr.copy()
        cv2.drawContours(annotated, contours, -1, (0,255,0), 2)
      else:
        annotated_frame = cv2.cvtColor(current_frame_np, cv2.COLOR_RGB2BGR)
        annotated_frame_filename = os.path.join(annotated_frames_dir, f"{current_frame_index:05d}.jpg")
        cv2.imwrite(annotated_frame_filename, annotated_frame)

print(f"Finished annotating and saving {len(frame_names)} frames.")

h5f.close()

# Get the list of annotated frame filenames
annotated_frame_names = sorted([f for f in os.listdir(annotated_frames_dir) if f.endswith('.jpg')])

if not annotated_frame_names:
    print("No annotated frames found in the directory.")
else:
    # Read the first frame to get dimensions
    first_frame_path = os.path.join(annotated_frames_dir, annotated_frame_names[0])
    first_frame = cv2.imread(first_frame_path)
    height, width, layers = first_frame.shape

    # Define the output video filename
    output_video_filename = "annotated_video.avi"

    # Adjust if necessary.
    frame_rate = 20

    fourcc = cv2.VideoWriter_fourcc(*'XVID') # Or other codecs like 'MP4V'
    out = cv2.VideoWriter(output_video_filename, fourcc, frame_rate, (width, height))

    print(f"Creating video: {output_video_filename}")

    # Write each annotated frame to the video
    for i, frame_name in enumerate(annotated_frame_names): # Added enumerate to get frame index
        frame_path = os.path.join(annotated_frames_dir, frame_name)
        frame = cv2.imread(frame_path)

        # Display the first frame with a border to confirm it's read correctly
        '''
        if i == peaks[0]:
             plt.figure(figsize=(10, 10))
             plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) # Convert from BGR to RGB for matplotlib
             plt.title(f"Frame {i} before writing to video")
             plt.axis('off')
             #plt.show()


        out.write(frame)
        '''
    # Release the VideoWriter object
    out.release()

    print(f"Video '{output_video_filename}' created successfully.")

