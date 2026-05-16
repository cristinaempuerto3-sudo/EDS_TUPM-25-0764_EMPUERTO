# CNC Surface Roughness Analytics (MAN-01)

## Project Description

This project analyzes CNC machining data from two datasets (Exp1 and Exp2) to study how machining parameters affect surface roughness (Ra).


The workflow includes:
- Loading and merging datasets
- Cleaning data (removing duplicates and checking missing values)
- Applying a unique filter (TCond = 0.1)
- Computing basic statistics
- Generating graphs and animations

---

## Run Instructions

Install dependencies:
pip install pandas numpy matplotlib seaborn pillow

Run the program:
python main.py

---

## Output

After running the program, the following files will be created:

**data/**
- dataset_original.csv
- dataset_cleaned.csv

**outputs/**
- PNG graphs (histogram, scatter plot, heatmap)
- GIF animations (Ra trend, Feed rate vs Ra)
