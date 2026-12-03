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
from sklearn.metrics import r2_score # to compare the models

# The program is in the "code" folder and the data is in the "data" folder.
# "../" means: go up one folder first, then into "data".
INPUT_FILE = "../data/co2_mm_mlo.csv"
# the two files our program creates at the end
RESULTS_FILE = "co2_results.csv"
GROWTH_FILE = "co2_growth_rate.csv"


def load_data(filename):
    """
    Read the NOAA CSV file and return its rows as a 2D list.

    filename: where the CSV file is
    returns:  a 2D list where each row is a list of text values,
              like ['1990', '7', '1990.5417', '356.24', ...]
              (an empty list if the file can't be found or read)

    The NOAA file starts with a lot of notes that begin with '#'.
    Those are not data, so we skip them.
    """
    # this list will hold every row we keep
    rows = []
