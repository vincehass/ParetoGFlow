# Data Sources for ParetoGFlow

This document describes the real-world event logs available for testing and benchmarking ParetoGFlow.

---

## 📦 Included Sample Data

The installation scripts automatically download several small sample logs:

### 1. Running Example (running_example.xes)
- **Size**: ~10 KB, 6 traces
- **Source**: PM4Py examples
- **Description**: Simple synthetic process with basic patterns
- **Use case**: Quick testing and verification
- **Download**: Automatic via `scripts/download_data.py`

### 2. Receipt Process (receipt.xes)
- **Size**: ~50 KB, 100+ traces
- **Source**: PM4Py examples
- **Description**: Receipt handling process
- **Use case**: Small-scale benchmarking
- **Download**: Automatic via `scripts/download_data.py`

---

## 🌍 Real-World BPI Challenge Logs

### BPI Challenge 2012 - Hospital Loan Application
- **Size**: ~60 MB, 13,087 traces
- **URL**: https://data.4tu.nl/articles/dataset/BPI_Challenge_2012/12689204
- **Description**: Dutch hospital loan application process
- **Activities**: 36 activities
- **Characteristics**: Complex loops, many activities, real timestamps
- **Terms**: Requires accepting 4TU.ResearchData terms

**Manual Download Steps:**
```bash
# 1. Visit https://data.4tu.nl/articles/dataset/BPI_Challenge_2012/12689204
# 2. Accept terms and download BPI_Challenge_2012.xes.gz
# 3. Save to data/real/
# 4. Decompress: gunzip data/real/BPI_Challenge_2012.xes.gz
```

### BPI Challenge 2013 - Incidents
- **Size**: ~3 MB, 7,554 traces
- **URL**: https://data.4tu.nl/articles/dataset/BPI_Challenge_2013_incidents/12693914
- **Description**: Incident management at Volvo IT Belgium
- **Activities**: 13 activities
- **Characteristics**: Relatively simple, good for medium-scale testing
- **Recommended**: Yes - good balance of complexity and size

**Manual Download Steps:**
```bash
# 1. Visit https://data.4tu.nl/articles/dataset/BPI_Challenge_2013_incidents/12693914
# 2. Download and save to data/real/
# 3. Decompress: gunzip data/real/BPI_Challenge_2013_incidents.xes.gz
```

### BPI Challenge 2017 - Loan Application
- **Size**: ~200 MB, 31,509 traces
- **URL**: https://data.4tu.nl/articles/dataset/BPI_Challenge_2017/12696884
- **Description**: Loan application process at Dutch financial institution
- **Activities**: Multiple sub-logs available
- **Characteristics**: Very large, multiple perspectives
- **Use case**: Large-scale benchmarking

### BPI Challenge 2020 - Travel Permits
- **Size**: ~150 MB, 10,500 traces
- **URL**: https://data.4tu.nl/articles/dataset/BPI_Challenge_2020/12715853
- **Description**: Travel permit application process
- **Activities**: Domestic and international variants
- **Characteristics**: Recent, well-structured, multiple variants
- **Recommended**: Yes - clean, modern process

---

## 🧪 Generated Synthetic Logs

Generated automatically by `scripts/generate_synthetic_logs.py`:

### 1. Sequential Pattern (sequential.xes)
- **Pattern**: A → B → C
- **Traces**: 100 (configurable)
- **Use case**: Testing basic sequence detection

### 2. Choice Pattern (choice.xes)
- **Pattern**: A → (B ⊕ C) → D
- **Traces**: 100
- **Use case**: Testing XOR detection

### 3. Parallel Pattern (parallel.xes)
- **Pattern**: A → (B ∥ C) → D
- **Traces**: 100
- **Use case**: Testing parallel activity detection

### 4. Loop Pattern (loop.xes)
- **Pattern**: A → (B → C)* → D
- **Traces**: 100
- **Use case**: Testing loop detection

### 5. Complex Pattern (complex.xes)
- **Pattern**: Multi-operator combination
- **Traces**: 100
- **Use case**: Comprehensive testing
- **Contains**: Sequences, choices, loops, parallel activities

**Generate Custom Synthetic Logs:**
```bash
python scripts/generate_synthetic_logs.py --n_traces 200 --output data/synthetic
```

---

## 📊 Recommended Data for Different Use Cases

### Quick Testing (< 1 minute)
- `running_example.xes` - Very fast, basic verification
- `simple_sequence.csv` - Minimal synthetic log

### Development & Debugging (1-5 minutes)
- `receipt.xes` - Small real-world log
- `choice.xes`, `parallel.xes` - Specific pattern testing

### Research Benchmarking (10-30 minutes)
- **BPI 2013 Incidents** - Good balance of size and complexity
- `complex.xes` - Comprehensive synthetic benchmark

### Large-Scale Evaluation (1+ hours)
- **BPI 2012** - Large hospital process
- **BPI 2020** - Modern, clean process

### Ablation Studies
- Generate multiple synthetic logs with varying:
  - Number of traces (50, 100, 500, 1000)
  - Pattern complexity (sequential, choice, complex)
  - Noise levels (add random events)

---

## 🔧 Data Preprocessing

### Loading Logs in Python

```python
import pm4py

# Load XES file
log = pm4py.read_xes('data/real/running_example.xes')

# Load CSV file
import pandas as pd
df = pd.read_csv('data/real/simple_sequence.csv')
log = pm4py.convert_to_event_log(df)

# Subsample large logs
from pm4py.objects.log.obj import EventLog
import numpy as np

n_subsample = 1000
indices = np.random.choice(len(log), min(n_subsample, len(log)), replace=False)
subsampled_log = EventLog([log[i] for i in indices])
```

### Filtering and Cleaning

```python
# Filter by variant frequency
from pm4py.algo.filtering.log.variants import variants_filter
filtered_log = variants_filter.filter_log_variants_percentage(log, percentage=0.8)

# Filter by activity occurrence
from pm4py.algo.filtering.log.attributes import attributes_filter
filtered_log = attributes_filter.filter_log_events_attr_values(
    log, 'concept:name', ['ActivityA', 'ActivityB']
)

# Remove incomplete traces
filtered_log = [trace for trace in log if len(trace) >= 3]
```

---

## 📥 Adding Your Own Data

### Requirements for Event Logs

1. **XES Format** (preferred) or **CSV**
2. **Required attributes**:
   - `concept:name` - Case ID
   - `concept:name` - Activity name (in events)
   - `time:timestamp` - Timestamp

3. **Optional attributes**:
   - `org:resource` - Resource/user
   - `lifecycle:transition` - Event lifecycle

### CSV Format Example

```csv
case_id,activity,timestamp,resource
case_1,Start,2024-01-01 08:00:00,System
case_1,ActivityA,2024-01-01 08:05:00,User1
case_1,ActivityB,2024-01-01 08:10:00,User2
case_1,End,2024-01-01 08:15:00,System
case_2,Start,2024-01-01 09:00:00,System
...
```

### Converting to XES

```python
import pandas as pd
import pm4py

# Load CSV
df = pd.read_csv('your_log.csv')

# Ensure correct column names
df = df.rename(columns={
    'case_id': 'case:concept:name',
    'activity': 'concept:name',
    'timestamp': 'time:timestamp'
})

# Convert to event log
log = pm4py.convert_to_event_log(df)

# Save as XES
pm4py.write_xes(log, 'data/real/your_log.xes')
```

---

## 📚 Citation for BPI Challenge Logs

If you use BPI Challenge logs in your research, please cite:

**BPI 2012:**
```
@misc{BPI2012,
  title={BPI Challenge 2012},
  author={van Dongen, B.F.},
  year={2012},
  publisher={4TU.ResearchData},
  doi={10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f}
}
```

**BPI 2013:**
```
@misc{BPI2013,
  title={BPI Challenge 2013 Incidents},
  author={Steeman, W.},
  year={2013},
  publisher={4TU.ResearchData},
  doi={10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee}
}
```

**BPI 2020:**
```
@misc{BPI2020,
  title={BPI Challenge 2020},
  author={van Dongen, B.F.},
  year={2020},
  publisher={4TU.ResearchData},
  doi={10.4121/uuid:52fb97d4-4588-43c9-9d04-3604d4613b51}
}
```

---

## 🆘 Troubleshooting

### Issue: Download fails
- Check internet connection
- Use manual download from 4TU.ResearchData
- Some logs require accepting terms of use

### Issue: Log too large
```bash
# Subsample in benchmark script
python experiments/benchmark_real.py \
    --log_path data/real/large_log.xes \
    --subsample 1000
```

### Issue: Out of memory
- Reduce `--batch_size`
- Reduce `--max_tree_size`
- Use smaller log or subsample
- Use CPU instead of GPU

### Issue: Corrupted XES file
```python
# Try repair or redownload
import pm4py
log = pm4py.read_xes('log.xes', return_legacy_log_object=True)
```

---

For more information, see:
- **SETUP_GUIDE.md** - Complete installation guide
- **QUICKSTART.md** - Quick start examples
- **README.md** - Full documentation

