"""Functions for analyzing fragrance preferences among queer respondents."""

import pandas as pd
import matplotlib.pyplot as plt

# Color palette used across all charts (queer/fragrance themed purples and pinks)
COLORS = ["#c084fc", "#f472b6", "#fb923c", "#facc15", "#34d399",
          "#22d3ee", "#818cf8", "#e879f9", "#f87171", "#a3e635"]

# Maps short readable names to the full Google Form column headers
COLUMNS = {
    "gender":      "What is your gender?",
    "sexuality":   "What is your Sexuality?",
    "masc_fem":    "are you more masc or fem leaning?",
    "top_bottom":  "which of these do you most resonate with the most?",
    "wear_least":  "  Which scent family do you like to wear the LEAST?  ",
    "repelled_by": "What scent/notes are you LEAST attracted to on a partner?",
}


def load_data(filepath):
    """
    Load and clean the survey CSV file exported from Google Forms.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with short column names and missing values handled.
    """
    # Read the CSV into a DataFrame (like a spreadsheet in Python)
    df = pd.read_csv(filepath)

    # Flip the COLUMNS dict so we can rename long headers to short nicknames
    rename_map = {long: short for short, long in COLUMNS.items() if long in df.columns}
    df = df.rename(columns=rename_map)

    # Drop the email and timestamp columns — we don't need them for analysis
    df = df.drop(columns=["email", "Timestamp"], errors="ignore")

    # Replace blank strings and text "None" with proper missing values (NaN)
    df = df.replace(["None", "none", "N/A", "n/a", ""], pd.NA)

    print(f"Loaded {len(df)} responses with {len(df.columns)} columns.")
    return df


def count_responses(df, column):
    """
    Count how often each unique answer appears in a column.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned survey DataFrame returned by load_data().
    column : str
        The short column name to count (e.g. 'gender', 'wear_least').

    Returns
    -------
    pd.Series
        Answer counts sorted from most to least common.
        Blank/missing answers are excluded automatically.
    """
    # value_counts() tallies each unique answer, dropna=True skips blanks
    counts = df[column].value_counts(dropna=True)
    return counts


def make_pie_chart(df, column, title):
    """
    Create and display a pie chart for a single survey question.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned survey DataFrame returned by load_data().
    column : str
        The short column name to visualize (e.g. 'gender', 'sexuality').
    title : str
        The chart title, also used as the saved filename.

    Returns
    -------
    None
    """
    # Get the answer counts for this column
    counts = count_responses(df, column)

    # Create a blank figure and axes to draw on
    fig, ax = plt.subplots(figsize=(7, 7))

    # Draw the pie chart
    ax.pie(
        counts,                       # the numbers that determine slice sizes
        labels=counts.index,          # the answer text for each slice
        autopct="%1.1f%%",            # show percentages with one decimal place
        colors=COLORS[:len(counts)],  # pull colors from our palette
        startangle=140,               # rotate so it doesn't start at 3 o'clock
        wedgeprops={"edgecolor": "white", "linewidth": 1.5}  # white borders between slices
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"charts/{title}.png", bbox_inches="tight", dpi=150)
    plt.show()
    print(f"Saved: charts/{title}.png")


def make_side_by_side_bar(df, group_col, value_col, group_a, group_b, title):
    """
    Create a side-by-side bar chart comparing two groups' responses.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned survey DataFrame returned by load_data().
    group_col : str
        The column used to split into two groups (e.g. 'masc_fem').
    value_col : str
        The column whose answers are being compared (e.g. 'wear_least').
    group_a : str
        The label for the left chart (e.g. 'Masc').
    group_b : str
        The label for the right chart (e.g. 'Fem').
    title : str
        The overall chart title, also used as the saved filename.

    Returns
    -------
    None
    """
    # Filter the DataFrame to just rows matching each group
    counts_a = df[df[group_col] == group_a][value_col].value_counts(dropna=True)
    counts_b = df[df[group_col] == group_b][value_col].value_counts(dropna=True)

    # Get all unique answers that appear in either group so both charts share the same x-axis
    all_answers = sorted(set(counts_a.index) | set(counts_b.index))

    # Reindex so both Series have every answer (fill missing ones with 0)
    counts_a = counts_a.reindex(all_answers, fill_value=0)
    counts_b = counts_b.reindex(all_answers, fill_value=0)

    # Create two side-by-side charts that share the same y-axis scale
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)

    # Left chart — Group A
    bars1 = ax1.bar(all_answers, counts_a.values, color="#818cf8", edgecolor="white")
    ax1.bar_label(bars1, padding=3, fontsize=10)  # number on top of each bar
    ax1.set_title(group_a, fontsize=13, fontweight="bold", color="#818cf8")
    ax1.set_ylabel("Number of respondents")
    ax1.set_ylim(0, max(counts_a.max(), counts_b.max()) + 2)  # same scale on both sides
    ax1.tick_params(axis="x", rotation=35)
    ax1.spines[["top", "right"]].set_visible(False)  # cleaner look

    # Right chart — Group B
    bars2 = ax2.bar(all_answers, counts_b.values, color="#f472b6", edgecolor="white")
    ax2.bar_label(bars2, padding=3, fontsize=10)
    ax2.set_title(group_b, fontsize=13, fontweight="bold", color="#f472b6")
    ax2.set_ylim(0, max(counts_a.max(), counts_b.max()) + 2)
    ax2.tick_params(axis="x", rotation=35)
    ax2.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"charts/{title}.png", bbox_inches="tight", dpi=150)
    plt.show()
    print(f"Saved: charts/{title}.png")


def make_heatmap(df, row_col, value_col, title, exclude_groups=None):
    """
    Create a heatmap matrix showing what percentage of each group
    chose each answer. Useful for comparing patterns across groups.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned survey DataFrame returned by load_data().
    row_col : str
        The column whose values become the rows (e.g. 'top_bottom').
    value_col : str
        The multi-select column to analyze (e.g. 'repelled_by').
        Answers separated by semicolons are split automatically.
    title : str
        The chart title, also used as the saved filename.
    exclude_groups : list, optional
        A list of row values to drop (e.g. ['Side'] for small sample sizes).

    Returns
    -------
    None
    """
    # Drop any groups we want to exclude (e.g. groups with too few responses)
    if exclude_groups:
        df = df[~df[row_col].isin(exclude_groups)]

    # Split semicolon-separated multi-select answers into individual rows
    rows = []
    for _, row in df.dropna(subset=[row_col, value_col]).iterrows():
        for answer in row[value_col].split(";"):
            rows.append({row_col: row[row_col], "answer": answer.strip()})
    exploded = pd.DataFrame(rows)

    # crosstab counts combinations; normalize="index" converts to row percentages
    matrix = pd.crosstab(exploded[row_col], exploded["answer"], normalize="index")

    # Order rows from Top to Bottom for readability
    order = ["Top", "Vers Top", "Vers", "Vers Bottom", "Bottom"]
    matrix = matrix.reindex([o for o in order if o in matrix.index])

    fig, ax = plt.subplots(figsize=(11, 6))

    # imshow draws the colored grid — PuRd goes from light purple to dark red
    im = ax.imshow(matrix.values, cmap="RdPu", aspect="auto")

    # Set the tick labels on each axis
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=35, ha="right", fontsize=11)

    # Add n= to each row label so the reader knows the group size
    ax.set_yticklabels(
        [f"{group} (n={len(df[df[row_col] == group])})" for group in matrix.index],
        fontsize=11
    )

    # Loop through every cell and write the percentage inside it
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = matrix.values[i, j]
            # Use white text on dark cells, black text on light cells
            text_color = "white" if value > matrix.values.max() * 0.6 else "black"
            ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                    fontsize=10, color=text_color)

    plt.colorbar(im, ax=ax, label="% of group")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(value_col.replace("_", " ").title(), fontsize=11)
    ax.set_ylabel(row_col.replace("_", " ").title(), fontsize=11)

    plt.tight_layout()
    plt.savefig(f"charts/{title}.png", bbox_inches="tight", dpi=150)
    plt.show()
    print(f"Saved: charts/{title}.png")