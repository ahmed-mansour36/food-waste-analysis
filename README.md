![Food Waste Analysis and Prediction](banner-food-waste.png)

# Food Waste Analysis and Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square)
![matplotlib](https://img.shields.io/badge/matplotlib-11557C?style=flat-square)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square)

Food waste is reported twice in this data: once in tons, once in the money it costs. The two columns move almost one for one, which makes the prediction problem easy and the number that comes out of it less impressive than it first looks. The notebook starts from a deliberately messy global food wastage file of 5,150 rows covering 20 countries, 8 food categories and the years 2018 to 2024, cleans it to 4,743 rows and 7 features, describes where the waste sits by country, category and year, and then fits two regressors to predict `Total Waste (Tons)`. Both land at a test R² of about 0.87, and [Limitations](#limitations) explains why that figure is one column reproducing another rather than a model finding the drivers of waste.

[The data](#the-data) · [Cleaning](#cleaning) · [Analysis](#analysis) · [Feature engineering](#feature-engineering) · [Modelling](#modelling) · [What the features say](#what-the-features-say) · [Figures](#figures) · [What is in this repository](#what-is-in-this-repository) · [How to run](#how-to-run) · [Limitations](#limitations) · [Author](#author)

## At a glance

- **Data** · 5,150 raw rows and 8 columns, messy on purpose, cleaned to 4,743 rows
- **Features** · 7, with `Total Waste (Tons)` as the target
- **Coverage** · 20 countries, 8 food categories, 2018 to 2024
- **Figures** · 9, all extracted to [`charts/`](charts/)
- **Models** · Linear Regression test R² 0.8679 · Random Forest test R² 0.8742
- **Strongest feature** · Economic Loss (Million $) at 88.5% of Random Forest importance, and [a leak](#the-strongest-feature-is-built-from-the-target)

## The data

`global_food_wastage_dataset_messy.csv` is a global food wastage table with 5,150 rows and 8 columns: `Country`, `Year`, `Food Category`, `Total Waste (Tons)`, `Economic Loss (Million $)`, `Avg Waste per Capita (Kg)`, `Population (Million)` and `Household Waste (%)`. It was written to be dirty, and it is: every one of the eight columns has missing values before cleaning, from 169 in household waste up to 414 in country, `Economic Loss (Million $)` arrives as text rather than a number, country names come in mixed case with `Usa` and `Uk` alongside their proper forms, unknown values appear as `Unknown`, `-` and `Nan`, and 48 rows are exact copies.

The file is not in this repository. [How to run](#how-to-run) says what to do about that.

## Cleaning

Section 3 fixes the mess in a stated order: strip and title-case country and food category, collapse the three unknown markers into one `Unknown`, normalise `Usa` and `Uk`, coerce the six numeric columns, turn negative values and household shares above 100% into missing, drop exact duplicates, then apply one declared rule for the rest.

The interesting part is what the duplicates turned out to be. Dropping exact copies takes 5,150 rows to 5,102, and then 4,790 of those 5,102 rows sit in a repeated `(Country, Year, Food Category)` combination, so the key is not an identifier: one key can carry up to ten rows with different values. Those rows are real observations, not copies, and the notebook keeps them, but the repeated key comes back to matter when the data is split for modelling.

The deletion rule was declared before it ran, which is the honest way to do it: drop a row with two or more missing key columns, or with four or more missing values anywhere. It removed 68 rows, leaving 5,034. Dropping rows with no target, which cannot be learned from, removed another 291 and left **4,743 rows**. What is still missing after that is spread thinly and fairly evenly: economic loss 9.04%, population 8.03%, country 7.23%, year 6.70%, waste per capita 6.54%, food category 5.42%, household waste 3.44%, and the target 0.00%.

## Analysis

Section 4 describes the cleaned frame before anything is modelled. Two of the descriptive results are worth carrying forward.

The first is that missingness has no structure. Broken down by country, by food category and by year, the missing share of every numeric column stays inside a narrow band, roughly 2% to 13%, with no country, category or year standing out. Of the 4,743 rows, 2,893 are complete, 918 are missing key information and 932 have complete keys but at least one missing numeric value. Missingness here looks like noise rather than something a group-aware fill would fix, which is why the model fills with a plain training median.

The second is that the data has no outliers to speak of. The IQR rule flags 47 rows, all of them in `Year`, and zero rows in total waste, economic loss, waste per capita, population and household waste. The lower bound for total waste comes out at -24,628 and the upper at 74,690, wider than the data goes, so every measurement sits inside it.

The descriptive tables then run through waste by country, by category, by year, the top category in each year and in each country, household waste distribution, economic loss against waste, population against waste, and the category trend across years. What they show is how flat this dataset is. Country totals for the fifteen largest run from 5.20 million tons to 6.18 million, with country averages between 23,980 and 27,121. Category totals follow row counts almost exactly, from 16.05 million tons over 637 Prepared Food rows down to 12.36 million over 510 Grains & Cereals rows. Yearly averages move between 24,402 and 25,772 tons. The winning category changes from year to year (Grains & Cereals in 2018, Dairy Products in 2019, Beverages in 2020 and 2021, Grains & Cereals in 2022, Dairy Products in 2023, Beverages in 2024), which is what you would expect when the differences are inside the noise.

The 2018 to 2024 comparison in the trend table is small too: Grains & Cereals falls from 26,893 to 23,936 tons and Meat & Seafood from 26,288 to 21,678, while Beverages rises from 26,182 to 28,561 and Prepared Food from 24,197 to 26,457. Every category stays within about 18% of where it started over seven years.

One comparison in this part is a review rather than a step in the pipeline: a group-median imputation that fills each column from the median of its `Country` and `Food Category` group (or `Country` and `Year` for population), then from the global median. It clears all five numeric columns to zero missing, and the notebook then sets it aside. The model fills from the training set only, which is the version that does not leak.

## Feature engineering

Section 6 does the split first, before any preprocessing, so nothing from the test rows reaches the training work: 3,794 rows train, 949 test, 20% held out with `random_state=42`.

After the split, text columns are filled with `Unknown`, `Year` is cast to a string so it can be treated as a category rather than a quantity, the four numeric features are filled with their training medians, `get_dummies` expands the three categorical columns to 40 columns in total, and `StandardScaler` is fitted on the training numerics and applied to both sides. The 40 columns are the 4 numeric features plus 36 dummies for country, year and category.

## Modelling

Section 7 fits the same two models on the same 40 columns and the same split, and reports the same five numbers for each.

| Model | Training R² | Testing R² | MAE | MSE | RMSE |
|---|---|---|---|---|---|
| Linear Regression | 0.8634 | 0.8679 | 3341.37 | 28,317,783.73 | 5321.45 |
| Random Forest | 0.9804 | 0.8742 | 3151.37 | 26,960,015.41 | 5192.30 |

Random Forest is the better model on the test set by 0.006 R², 190 in MAE and 129 in RMSE, and the worse one on the training set by a wide margin: 0.9804 against 0.8634, a gap of 0.106 between how it fits what it saw and how it performs on what it did not. Linear Regression barely moves, 0.8634 training against 0.8679 test. On 100 unpruned trees over 40 mostly-dummy columns, that is what overfitting looks like, and [Limitations](#the-random-forest-overfits-the-linear-model-holds) says which of the two I would put in front of anyone.

The rest of the section plots predicted against actual for both models, and the Random Forest residuals. The residuals are tight below about 20,000 tons and fan out to plus or minus 25,000 above it, and the dense vertical line of them at a predicted 25,000 is worth explaining: those are the rows whose economic loss was missing and filled with the training median, so they all get the same prediction whatever their actual waste.

## What the features say

Random Forest importance on the 40 encoded columns, as the notebook computed it:

| Feature | Importance |
|---|---|
| Economic Loss (Million $) | 0.885014 |
| Population (Million) | 0.022599 |
| Avg Waste per Capita (Kg) | 0.022421 |
| Household Waste (%) | 0.021961 |
| Food Category_Prepared Food | 0.001954 |
| Year_2024.0 | 0.001950 |
| Food Category_Beverages | 0.001900 |
| Year_2022.0 | 0.001732 |
| Year_2019.0 | 0.001700 |
| Food Category_Frozen Food | 0.001645 |

One feature holds 88.5% of the importance and every other column in the model is under 2.3%. That is not a model that found a driver of food waste. Economic loss is what waste costs, so the column is close to a function of the target, and the model is using it to read the answer back. The correlation tables say the same thing before any model is fitted: 0.9743 Pearson and 0.98 Spearman between economic loss and total waste across all 4,743 rows, and between 0.97 and 0.979 inside every one of the 20 countries, while population, waste per capita and household waste each sit at or below 0.03. [The strongest feature is built from the target](#the-strongest-feature-is-built-from-the-target) takes this apart.

## Figures

Four of the nine figures carry the story. The heatmap is the leak in one image: two columns at 0.97 and every other pair at or below 0.03. The scatter shows why, because the points run along a line rather than sitting in a cloud. Population against waste is the opposite of that, a cloud with nothing in it. The last panel shows the fit those two facts produce.

![Correlation heatmap](charts/01-correlation-heatmap.png)

*Pearson correlation of the five numeric columns. Economic loss against total waste is 0.97; every other pair is 0.03 or below.*

![Economic loss against total waste](charts/05-economic-loss-vs-total-waste.png)

*A correlation of 0.9743 plotted. This is the shape of a derived column, not of two independent measurements.*

![Population against total waste](charts/06-population-vs-total-waste.png)

*Population against total waste, correlation 0.018. Uniform to the eye, which is what "no signal" looks like.*

![Actual against predicted](charts/08-actual-vs-predicted.png)

*Test-set predictions against actual values. Both models track the ideal line. The horizontal band at about 25,000 tons in the linear panel is the rows whose economic loss was imputed, and they all land on the same prediction.*

The other five are in [`charts/`](charts/):

| Figure | What it shows |
|---|---|
| [`02-average-waste-by-year.png`](charts/02-average-waste-by-year.png) | Average total waste per year. The seven real years collapse into one point at the left because the axis is stretched to reach the 9999 code |
| [`03-household-waste-distribution.png`](charts/03-household-waste-distribution.png) | Histogram of household waste share: a flat band from 30% to 70% |
| [`04-numeric-distributions-boxplots.png`](charts/04-numeric-distributions-boxplots.png) | Boxplots for the five numeric columns, every one of them symmetrical and outlier-free |
| [`07-category-trend-across-years.png`](charts/07-category-trend-across-years.png) | Average waste per category across the years, on the same stretched axis, so the years are unreadable and the 9999 group dominates the right side |
| [`09-random-forest-residuals.png`](charts/09-random-forest-residuals.png) | Random Forest residuals against predictions: tight at the low end, fanning out above 20,000 tons, with the imputed rows stacked at 25,000 |

The two year charts are linked rather than embedded for a reason. Plotting `Year` with the 9999 code in it stretches the axis to 10,000, so 2018 to 2024 land on top of each other at the left edge. The trend table in section 4.15 is the readable version of the same information, and it is what the [year finding](#analysis) is drawn from.

## What is in this repository

| Path | What it is |
|---|---|
| `Global_Food_Wastage_Project.ipynb` | The notebook: 111 cells, 56 markdown and 55 code, sections 1 to 8, with its outputs kept |
| `charts/` | The nine figures the notebook draws, extracted from its stored outputs as PNGs |
| `banner-food-waste.png` | The header image at the top of this page |
| `README.md` | This page |

Not in this repository: the dataset. The notebook reads it from a local path, and it is not redistributed here.

## How to run

What you need:

- The dataset, `global_food_wastage_dataset_messy.csv`. It is a global food wastage table of 5,150 rows and the 8 columns listed above. The notebook does not record where it was downloaded from, so there is no link to follow here: use the same file, or your own copy of the same shape.
- Python 3 with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` and `jupyter`. `pip install pandas numpy matplotlib seaborn scikit-learn jupyter` covers all of it.
- About a minute of runtime. The Random Forest is 100 trees on 3,794 rows.

Then:

1. Open `Global_Food_Wastage_Project.ipynb`.
2. Point it at your copy of the CSV. The second code cell reads `E:\data_analysis_project\global_food_wastage_dataset_messy.csv`, a path from the Windows machine the notebook was written on, so change it to wherever your file sits. Section 3 ends by writing `global_food_wastage_dataset_cleaned.csv` next to it, and that path needs the same change.
3. Run all cells. The split and the forest are seeded at 42, so the numbers in this README reproduce on the same file.

## Limitations

### The strongest feature is built from the target

Economic Loss (Million $) carries 0.885 of the Random Forest's importance, and it is close to a deterministic function of the thing being predicted: waste in tons multiplied by a price per ton. The notebook's own numbers show it before any model runs. The two columns correlate at 0.9743 Pearson and 0.98 Spearman, the relationship holds inside all 20 countries at between 0.97 and 0.979, and their means sit almost on top of each other, 25,043 in millions of dollars against 25,054 in tons.

So the test R² of 0.87 is mostly the model rediscovering the target through a column derived from it. It measures how well economic loss reproduces total waste, not how well waste can be predicted from independent drivers. The remaining features, population, waste per capita, household waste share, country, category and year, between them carry almost no signal: none correlates above 0.03 with the target, and every one of them together holds 11.5% of the forest's importance, 6.7% of it in the three other numeric features.

The honest next step is to drop economic loss and re-run both models on the six remaining features, then report whatever R² that gives, even if it is near zero. That re-run is not done here, and the numbers in this README are the ones this run produced, with the leak in place.

### The Random Forest overfits, the linear model holds

0.9804 on the training rows against 0.8742 on the test rows is a gap of 0.106, on 100 unpruned trees and 40 columns that are mostly country, year and category dummies. Linear Regression moves 0.8634 to 0.8679, a gap of 0.005. I would trust the linear model. Its test score is the one that says something about rows it has never seen, and the forest's extra 0.006 R² on test does not buy back a model that has memorised its training data. Once economic loss is removed and the signal gets thin, a forest will fit noise even harder, which is another reason the simpler model is the better place to start.

### The rows are not independent

4,790 of the 5,102 rows left after de-duplication share a `(Country, Year, Food Category)` key with at least one other row, with up to ten rows per key. A random 80/20 split scatters those siblings across both sides, so the test set contains rows that are near-copies of rows the model trained on. That makes both test R² figures optimistic. A grouped split, holding out whole keys rather than rows, is the fair test, and it is not done here.

### The year column has a 9999 code

47 rows carry `Year = 9999`. They survived cleaning because they are not missing, and they are the only rows the IQR rule flags. They are also the reason the year column's mean reads 2,105.8 rather than about 2021, and its skewness 9.55 and kurtosis 89.26. They are kept, since 47 rows in 4,743 do not move the models much, but any conclusion drawn about years should exclude them.

### The numbers look generated rather than measured

Five of the six numeric columns have no IQR outliers at all, total waste is capped just under 50,000 tons, household waste fills the 30% to 70% band evenly, and the correlations between the independent features and the target are all within 0.03 of zero. Real country-level food waste data does not look like this. It is worth knowing before reading anything into the country and category comparisons: they are properties of this file, not of the world.

## Author

**Ahmed Mansour**
