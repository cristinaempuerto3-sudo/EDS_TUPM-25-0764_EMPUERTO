# CNC Surface Roughness Analytics (MAN-01)

## Project Description

This project implements a Python-based engineering data pipeline for analyzing CNC machining surface roughness using experimental telemetry data. It follows a structured workflow: data ingestion, cleaning, filtering, statistical analysis, and visualization.

Two datasets (Exp1 and Exp2) are merged and preprocessed by removing missing values and duplicates. A unique filter based on tool condition (TCond) and cutting speed (vc) is applied to isolate relevant machining scenarios.

The system computes key statistical measures such as mean, median, variance, standard deviation, skewness, and outlier detection, and performs correlation and group comparison analyses to study the relationship between machining parameters (ap, vc, f) and surface roughness (Ra).

---

## Run Instructions

Install dependencies:
pip install pandas numpy matplotlib seaborn pillow

Run the program:
python main.py

