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


    # if something goes wrong while reading, we show a message instead of crashing
    try:
        # "with" closes the file for us when we're done reading it
        with open(filename, "r") as file:
            reader = csv.reader(file)       # splits every line at the commas
            # go through the file one line at a time
            for row in reader:
                # skip empty lines
                if len(row) == 0:
                    continue
                # skip the notes (lines that start with '#')
                first_value = row[0].strip()
                if first_value == "" or first_value[0] == "#":
                    continue
                # everything else is the header row or a data row, so we keep it
                rows.append(row)
        # the count includes the header row, which process_data() skips later
        print("Loaded", len(rows), "rows (header row + data rows) from", filename)
    except FileNotFoundError:
        # the file isn't there, or the path is wrong
        print("Error: file not found:", filename)
    except UnicodeDecodeError:
        # the file isn't a normal text file (for example the wrong type of file)
        print("Error: the file could not be read as text:", filename)
        rows = []
    return rows

def process_data(rows):
    """
    clean rows (only keep needed values)

    rows --> the 2D list of text from load_data()
    returns: 2D list of numbers, where each row is:
    [year, month, decimal_date, co2]

    cleaning process
        - Skip header row ("year", "month", ...) because it's not data.
        - Change text --> numbers (if row can't be changed into
           numbers, it's broken (so we remove it)
        - Remove values that can't be real because carbon dioxide qty can never be <=0
           and NOAA has used -99.99 to mark missing values; in the current
           file NOAA already filled in the missing months, so usually nothing
           gets removed, but this keeps the program safe if bad values show up
    """
    # the clean rows go in here, and we count how many rows we throw out
    data = []
    removed = 0

    # go through every row from the file, one by one
    for row in rows:
        # 1. skip header row
        if row[0].strip() == "year":
            continue

        # 2. change text into numbers (if it doesn't work --> remove the row)
        # Year and month = whole numbers, so we use int(). The date and
        # CO2 have decimals, so we use float().
        try:
            year = int(row[0])
            month = int(row[1])
            decimal_date = float(row[2])
            co2 = float(row[3])
        except (ValueError, IndexError):
            removed = removed + 1
            continue


        # --> remove values that can't be real measurements.
        # CO2 must be > 0 (so -99.99 is removed) and below 1000 ppm
        # AND the date must be between 1900 and 2100!
        # writing it as "bigger than ... and smaller than ..." also removes
        # weird values like "nan" or "inf" (which would break the regression)
        valid_co2 = co2 > 0 and co2 < 1000
        valid_date = decimal_date > 1900 and decimal_date < 2100
        if not (valid_co2 and valid_date):
            removed = removed + 1
            continue

        # the row is good, so we keep only the 4 values we need
        # (the other columns in the file aren't used in our analysis)
        data.append([year, month, decimal_date, co2])

    # show how many rows were removed and kept, so we can check cleaning
    print("Removed", removed, "invalid or missing rows")
    print("Rows kept after cleaning:", len(data))
    return data

def compute_growth(data):
    """
    work out how much CO2 went up in a single year (units: ppm/year)

    data: the clean 2D list [year, month, decimal_date, co2]
    returns --> a 2D list where each row is [decimal_date, growth]

    FOR EVERY MONTH: CO2 this month - CO2 in the same month last year
        --> comparing same month on purpose: CO2 goes up and down during every
    year because of plants (decay in fall/winter vs growth in spring/summer), so comparing july with july (and not w/ january)
    cancels that out and only shows the REAL yearly increase
    """
    #yearly increases go in here
    growth = []

    #starting at index 12 (because the first year has no "last year" to compare to)
    for i in range(12, len(data)):
        #this month and the month 12 rows before it
        current = data[i]
        previous = data[i - 12]

        #make sure row 12 places back really is the same month one year
        #earlier (it wouldn't be if month had been removed while cleaning)
        if previous[0] == current[0] - 1 and previous[1] == current[1]:
            yearly_increase = current[3] - previous[3]
            growth.append([current[2], yearly_increase])

    #show how many growth values we calculated
    print("Growth rates computed:", len(growth))
    return growth

def model_data(data):
    """
    fit linear regression and polynomial regression (2nd deg),
    compare and print results' meaning

    data:

    returns a 2D list where each row is [year, month, decimal_date, co2, linear_prediction, polynomial_prediction]

    X (independent var) = time, in years since the 1rst measurement
    y (dependant var) = CO2, in ppm
    """
    #take date column and CO2 column out of the 2D list
    dates = [row[2] for row in data]
    co2_values = [row[3] for row in data]

    #Instead of normal year (like 1990), we count the qty of yrs since the 1srt measurement
    # **1958 is t = 0, and b0 in our equation is the CO2 level in 1958 instead of a meaningless value for year 0
    start_date = dates[0]
    years_since_start = [date - start_date for date in dates]

    # scikit-learn needs X as one column (2D array) and y as a normal list
    X = np.array(years_since_start).reshape(-1, 1)
    y = np.array(co2_values)

    # Model 1 --> linear regression, aka CO2 = b0 + b1 * t
    # straight line, so it assumes CO2 goes up by the same amount every year
    linear_model = LinearRegression()
    linear_model.fit(X, y)  # find the best b0 and b1

    linear_pred = linear_model.predict(X)       # predicted CO2 for every month

    # Model 2: polynomial regression of degree 2: CO2 = b0 + b1*t + b2*t^2
    # PolynomialFeatures turns the t column into two columns t and t^2
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)              # X becomes [t, t^2]
    poly_model = LinearRegression()
    poly_model.fit(X_poly, y)                   # finds the best b0, b1 and b2
    poly_pred = poly_model.predict(X_poly)      # predicted CO2 for every month

    # R^2 tells us how well each model fits our data (1 would be perfect)
    r2_linear = r2_score(y, linear_pred)
    r2_poly = r2_score(y, poly_pred)

    # the numbers in each equation
    b0_lin = linear_model.intercept_            # CO2 at the start (t = 0)
    b1_lin = linear_model.coef_[0]              # how many ppm CO2 goes up per year
    b0_poly = poly_model.intercept_             # CO2 at the start (t = 0)
    b1_poly = poly_model.coef_[0]               # the number in front of t
    b2_poly = poly_model.coef_[1]               # the number in front of t squared

    # print the results so we can read them and use them in our report
    print("\nMODEL RESULTS")
    print(f"X = years since {start_date:.2f}, y = CO2 (ppm)")

    print("\nLinear regression:")
    print(f"  CO2 = {b0_lin:.2f} + {b1_lin:.4f} * t")
    print(f"  R^2 = {r2_linear:.4f}")
    print(f"  On average, CO2 increased by {b1_lin:.2f} ppm per year.")

    print("\nPolynomial regression (degree 2):")
    print(f"  CO2 = {b0_poly:.2f} + {b1_poly:.4f} * t + {b2_poly:.6f} * t^2")
    print(f"  R^2 = {r2_poly:.4f}")

    # How fast the curve is going up at time t is b1 + 2 * b2 * t
    # (so the slope of the curve)
    t_end = years_since_start[-1]
    rate_start = b1_poly
    rate_end = b1_poly + 2 * b2_poly * t_end
    print(f"  Rate of increase at the start: {rate_start:.2f} ppm per year")
    print(f"  Rate of increase at the end:   {rate_end:.2f} ppm per year")

    # b2 answers our question: if it's positive, the curve bends upward,
    # which means CO2 is going up faster and faster
    if b2_poly > 0:
        print("  b2 is positive, so the curve bends upward:")
        print("  CO2 is not only rising, it is rising faster over time.")

    # What we see in the data:
    # The more time passes, the higher CO2 gets (a positive relationship)
    # The rise curves upward, so every year CO2 goes up a bit more than before
    # CO2 also goes up and down every year (highest around May, lowest around
    #   September-October) because plants take in CO2 while they grow
    #   Neither model follows this yearly wave (they only follow the long-term trend)
    print("\nTrends observed:")
    print("  - Positive relationship: CO2 increases as time increases.")
    print("  - The increase is accelerating (the curve bends upward).")
    print("  - CO2 also rises and falls every year (seasonal cycle caused by plant growth).")

    # Which model is better (The one with the higher R squared)
    if r2_poly > r2_linear:
        print("\nThe polynomial model fits the data better (higher R^2), because it")
        print("follows the upward curve that the straight line cannot follow.")
        print("Neither model captures the seasonal ups and downs within each year.")
    else:
        print("\nThe polynomial model does not fit better than the linear model.")

    # Predictions for future years
    # These go past our data (extrapolation)
    # so we can't fully trust them
    # The future years have to be changed into "years since 1958" first (just like our data was)
    future_years = [2030, 2040, 2050]
    future_t = np.array([year - start_date for year in future_years]).reshape(-1, 1)
    future_linear = linear_model.predict(future_t)
    future_poly = poly_model.predict(poly.transform(future_t))

    # print each future year with both predictions
    print("\nPredictions (extrapolation):")
    for i in range(len(future_years)):
        print(f"  {future_years[i]}: linear = {future_linear[i]:.1f} ppm, "
              f"polynomial = {future_poly[i]:.1f} ppm")

    # put each month's data and both predictions together in one row
    modeled = []
    for i in range(len(data)):
        row = data[i]
        # row[0] to row[3] are the year, month, date and CO2
        modeled.append([row[0], row[1], row[2], row[3], linear_pred[i], poly_pred[i]])
    return modeled

def plot_line(modeled):
    """Line plot of the monthly CO2 over time (the long-term rise and the yearly wave)."""
    # take the dates and CO2 values out of our 2D list
    dates = [row[2] for row in modeled]
    co2_values = [row[3] for row in modeled]

    plt.plot(dates, co2_values, color="blue", label="Monthly mean CO2")
    plt.title("Atmospheric CO2 at Mauna Loa Over Time")
    plt.xlabel("Year")
    plt.ylabel("CO2 concentration (ppm)")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_scatter_models(modeled):
    """
    Scatter plot of the real data (time vs CO2) with both regression lines
    drawn on top, so we can see which model follows the data better.
    """
    # the real data then what each model predicted for the same months
    dates = [row[2] for row in modeled]
    co2_values = [row[3] for row in modeled]
    linear_pred = [row[4] for row in modeled]
    poly_pred = [row[5] for row in modeled]

    plt.scatter(dates, co2_values, color="gray", s=5, label="Measured CO2")  # s = dot size
    plt.plot(dates, linear_pred, color="red", label="Linear regression")
    plt.plot(dates, poly_pred, color="green", label="Polynomial regression (degree 2)")
    plt.title("CO2 vs Time: Linear vs Polynomial Regression")
    plt.xlabel("Year")
    plt.ylabel("CO2 concentration (ppm)")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_growth(growth):
    """
    Line plot of how much CO2 went up each year.
    If this line goes up over time, CO2 is rising faster and faster.
    """
    # column 0 is the date, column 1 is how much CO2 went up that year
    dates = [row[0] for row in growth]
    rates = [row[1] for row in growth]

    plt.plot(dates, rates, color="purple", label="Yearly growth rate")
    plt.title("Yearly Increase in Atmospheric CO2 at Mauna Loa")
    plt.xlabel("Year")
    plt.ylabel("Growth rate (ppm per year)")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_density(growth):
    """
    Density plot of the yearly growth rate, older years vs recent years.
    If the recent curve is more to the right, CO2 is growing faster now.
    """
    # find the year in the middle of the record ( // divides without decimals )
    middle = len(growth) // 2
    split_year = int(growth[middle][0])

    # put the growth rates into two groups: before and after that year
    early = [row[1] for row in growth if row[0] < split_year]
    recent = [row[1] for row in growth if row[0] >= split_year]

    sns.kdeplot(early, fill=True, color="blue", label=f"Before {split_year}")
    sns.kdeplot(recent, fill=True, color="orange", label=f"{split_year} and after")
    plt.title("Distribution of the Yearly CO2 Growth Rate")
    plt.xlabel("Growth rate (ppm per year)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_data(modeled, growth):
    """Show all the plots one by one (close a plot window to see the next one)."""
    plot_line(modeled)               # 1. line plot of CO2
    plot_scatter_models(modeled)     # 2. scatter plot with both models

    # the growth plots need at least 2 years of data to make sense
    if len(growth) < 4:
        print("Not enough data to plot the growth rate (at least 2 years are needed).")
        return
    plot_growth(growth)              # 3. line plot of the growth rate
    plot_density(growth)             # 4. density plot


def save_results(modeled, growth):
    """
    Save our results into two CSV files using open() and write().

    co2_results.csv:     every month with the real CO2, both predictions and the differences
    co2_growth_rate.csv: every month with how much CO2 went up that year
    """
    try:
        # file 1: data + predictions + differences ("w" means write)
        with open(RESULTS_FILE, "w") as file:
            # the first line has the column names
            file.write("year,month,decimal_date,co2_ppm,linear_prediction_ppm,"
                       "polynomial_prediction_ppm,linear_residual_ppm,polynomial_residual_ppm\n")
            # then one line per month, rounded to 2 decimals so it's easy to read
            for row in modeled:
                co2 = row[3]
                linear = row[4]
                poly = row[5]
                file.write(f"{row[0]},{row[1]},{row[2]:.4f},{co2:.2f},{linear:.2f},"
                           f"{poly:.2f},{co2 - linear:.2f},{co2 - poly:.2f}\n")

        # file 2: the growth rates
        with open(GROWTH_FILE, "w") as file:
            # column names first, then one line per month
            file.write("decimal_date,growth_rate_ppm_per_year\n")
            for row in growth:
                file.write(f"{row[0]:.4f},{row[1]:.2f}\n")

        print("Results saved to", RESULTS_FILE, "and", GROWTH_FILE)
    except OSError:
        # this happens if a CSV file can't be written, usually because it's open in Excel
        print("Error: could not save the results. Close the CSV files if they are")
        print("open in Excel or another program, then run the program again.")


def main():
    """Run the whole program, one step after the other, in the right order."""
    # 1. read the file
    rows = load_data(INPUT_FILE)
    if len(rows) == 0:
        print("No data loaded. Make sure co2_mm_mlo.csv is in the data folder.")
        return

    # 2. clean the data
    processed = process_data(rows)
    # the models need data to work with, so we stop here if there's almost none
    if len(processed) < 3:
        print("Not enough valid data to build the models (at least 3 rows are needed).")
        return

    # 3. work out the yearly growth rate
    growth = compute_growth(processed)

    # 4. fit both regression models and print what they mean
    modeled = model_data(processed)

    # 5. show the plots
    plot_data(modeled, growth)

    # 6. save the results into CSV files
    save_results(modeled, growth)


# start the program
main()





