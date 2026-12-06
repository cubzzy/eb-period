import csv, math, random, statistics, scipy
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "master_data.csv"
KNOWN_CLASSES = ['B', 'A', 'F', 'G', 'K', 'M']

# load the data and split the periods into groups
rows = list(csv.DictReader(open(DATA_FILE, encoding='utf-8-sig')))
random_periods = []   # periods of the random-sample stars
known_periods = []    # periods of the b-m stars

for row in rows:
    spectral_class = row['spectral_class'].strip().upper()
    period = float(row['period_d'])
    if spectral_class.startswith('RANDOM'):
        random_periods.append(period)
    elif spectral_class in KNOWN_CLASSES:
        known_periods.append(period)

# determining the skewness
def skew(values):
    """positive means a long tail to the right. 0 means symmetric. negative means long tail to the left."""
    return scipy.stats.skew(values) # scipy computes the Fisher-Pearson coefficient of skewness for a dataset

def bootstrap_skew_difference(group_a, group_b, n_trials=10000):
    """Resample both groups (with replacement) many times and record
    skew(a) - skew(b) each time. Returns the sorted differences."""
    differences = []
    for _ in range(n_trials):
        fake_a = random.choices(group_a, k=len(group_a))
        fake_b = random.choices(group_b, k=len(group_b))
        differences.append(skew(fake_a) - skew(fake_b))
    differences.sort()
    return differences

# run it on the raw periods, then on the log periods
random.seed(42)

for label in ['P', 'logP']:
    if label == 'P':
        groups = {'random': random_periods, 'known': known_periods}
    else:
        groups = {'random': [math.log10(p) for p in random_periods],
                  'known': [math.log10(p) for p in known_periods]}

    for name, values in groups.items():
        # D'Agostino test: is this group's skew bigger than chance would give a symmetric one?
        skew_p = scipy.stats.skewtest(values, alternative='greater').pvalue
        print(label, name, len(values),
              'skew %.3f p %.3g median %.3f max %.3f'
              % (skew(values), skew_p, statistics.median(values), max(values)))

    diffs = bootstrap_skew_difference(groups['random'], groups['known'])
    low = diffs[249]     # 2.5th percentile  (250th of 10000)
    high = diffs[9749]   # 97.5th percentile (9750th of 10000)
    observed = skew(groups['random']) - skew(groups['known'])
    print(label, 'diff %.3f +/- %.3f' % (observed, statistics.stdev(diffs)))
    print(label, 'diff %.3f CI %.3f %.3f' % (observed, low, high))

    # permutation test: shuffle which stars count as random vs known and see how often
    # the shuffled difference is as big as the real one
    shuffle_test = scipy.stats.permutation_test(
        (groups['random'], groups['known']),
        lambda a, b: skew(a) - skew(b),
        n_resamples=10000, rng=42)
    print(label, 'diff p-value %.3f' % shuffle_test.pvalue)
