"""
Programming in Science - Final Project
Maya Martinais, Nicole Keramarios, Leia Driscoll

Topic: How is the CO2 in our atmosphere rising: steadily or in an accelerating fashion?

We use linear and polynomial regression on the monthly CO2 measurements
from Mauna Loa (Hawaii) to see if CO2 goes up by the same amount every
year, or faster and faster.

Data source: NOAA Global Monitoring Laboratory
https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv
"""

# the libraries this program needs
import csv                                              # to read the CSV file
import numpy as np                                      # arrays for scikit-learn
import matplotlib.pyplot as plt                         # scatter and line plots
import seaborn as sns                                   # density plot (kdeplot)
from sklearn.linear_model import LinearRegression       # the regression model
from sklearn.preprocessing import PolynomialFeatures    # adds the t^2 column
from sklearn.metrics import r2_score                    # to compare the models