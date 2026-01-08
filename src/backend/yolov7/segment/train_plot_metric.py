import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Define column names based on the structure of your data
columns = ['epoch', 'train/box_loss', 'train/seg_loss', 'train/obj_loss', 'train/cls_loss',
           'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP_0.5(B)', 'metrics/mAP_0.5:0.95(B)',
           'metrics/precision(M)', 'metrics/recall(M)', 'metrics/mAP_0.5(M)', 'metrics/mAP_0.5:0.95(M)',
           'val/box_loss', 'val/seg_loss', 'val/obj_loss', 'val/cls_loss', 'x/lr0', 'x/lr1', 'x/lr2']
# Enter the no of rows
num_row1 = 268
num_row2 = 260
num_row3 = 274
num_row4 = 268
num_row5 = 282

# Read the CSV-like data into a pandas DataFrame
df1 = pd.read_csv('./seg/segment/results_csv/results_yolov5s_pre.csv', header=0, names=columns)
df2 = pd.read_csv('./seg/segment/results_csv/results_yolov5m_pre.csv', header=0, names=columns)
df3 = pd.read_csv('./seg/segment/results_csv/results_yolov5x_pre.csv', header=0, names=columns)
df4 = pd.read_csv('./seg/segment/results_csv/results_v7_L_pre.csv', header=0, names=columns)
df5 = pd.read_csv('./seg/segment/results_csv/results_v7x_L_pre.csv', header=0, names=columns)

# Display only the 'epoch' and 'train/box_loss' columns without repeating column names
selected_columns = ['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP_0.5(B)', 'metrics/mAP_0.5:0.95(B)',
                    'metrics/precision(M)', 'metrics/recall(M)', 'metrics/mAP_0.5(M)', 'metrics/mAP_0.5:0.95(M)',]

# Create 2 dataframes with selected columns
df1 = df1[selected_columns].head(num_row1)
df2 = df2[selected_columns].head(num_row2)
df3 = df3[selected_columns].head(num_row3)
df4 = df4[selected_columns].head(num_row4)
df5 = df5[selected_columns].head(num_row5)

# Plotting
fig, axs = plt.subplots(2, 4, figsize=(15, 10))

# Plot each graph individually in a subplot
for i, column in enumerate(selected_columns):
    row = i // 4
    col = i % 4
    axs[row, col].plot(df1[column][:num_row1], label='YOLOv5s_pretrained')
    axs[row, col].plot(df2[column][:num_row2], label='YOLOv5m_pretrained')
    axs[row, col].plot(df3[column][:num_row3], label='YOLOv5x_pretrained')
    axs[row, col].plot(df4[column][:num_row4], label='YOLOv7_pretrained')
    axs[row, col].plot(df5[column][:num_row5], label='YOLOv7x_pretrained')
    axs[row, col].set_title(column)
    axs[row, col].legend()

# Adjust layout
plt.tight_layout()

# Show the plot
# plt.show()

fig.savefig('./seg/segment/results_csv/train_val_metrics.png', dpi=300)

