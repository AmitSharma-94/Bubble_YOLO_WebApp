import pandas as pd
import matplotlib.pyplot as plt

# Define column names based on the structure of your data
columns = ['epoch', 'train/box_loss', 'train/seg_loss', 'train/obj_loss', 'train/cls_loss',
           'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP_0.5(B)', 'metrics/mAP_0.5:0.95(B)',
           'metrics/precision(M)', 'metrics/recall(M)', 'metrics/mAP_0.5(M)', 'metrics/mAP_0.5:0.95(M)',
           'val/box_loss', 'val/seg_loss', 'val/obj_loss', 'val/cls_loss', 'x/lr0', 'x/lr1', 'x/lr2']
# Enter the no of rows
num_row1 = 300
num_row2 = 300

# Read the CSV-like data into a pandas DataFrame
df1 = pd.read_csv('../runs/train-seg/results_from_pretrained.csv', header=0, names=columns)
df2 = pd.read_csv('../runs/train-seg/results_from_scratch.csv', header=0, names=columns)

# Display only the 'epoch' and 'train/box_loss' columns without repeating column names
selected_columns = ['train/box_loss', 'train/seg_loss', 'train/obj_loss', 'val/box_loss', 'val/seg_loss', 'val/obj_loss']

# Create 2 dataframes with selected columns
df1 = df1[selected_columns].head(num_row1)
df2 = df2[selected_columns].head(num_row2)

# Print the selected DataFrame without displaying column names twice
#print(selected_df.to_string(index=False))

# Plotting
fig, axs = plt.subplots(2, 3, figsize=(15, 10))

# Plot each graph individually in a subplot
for i, column in enumerate(selected_columns):
    row = i // 3
    col = i % 3
    axs[row, col].plot(df1[column][:num_row1], label='YOLOv7_pretrained')
    axs[row, col].plot(df2[column][:num_row2], label='YOLOv7_scratch')
    axs[row, col].set_title(column)
    axs[row, col].legend()

# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

fig.savefig('../runs/train-seg/results_pretrainedv1_fromscratch.png', dpi=300)


