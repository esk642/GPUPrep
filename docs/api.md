# API reference

**English** | [한국어](api.ko.md)

```python
import gpuprep as gpp
from gpuprep import col
```

- [Opening files](#opening-files)
- [Tables](#tables): [viewing](#viewing), [rows and columns](#rows-and-columns),
  [grouping](#grouping), [order and sampling](#order-and-sampling), [combining](#combining),
  [saving](#saving)
- [Expressions](#expressions): [creating](#creating-expressions), [operators](#operators),
  [missing values and conversion](#missing-values-and-conversion), [math](#math), [text](#text),
  [dates](#dates), [lists and arrays](#lists-and-arrays), [images and audio](#images-and-audio),
  [bytes and earlier rows](#bytes-and-earlier-rows), [aggregation](#aggregation)
- [Errors](#errors)

A table is a plan. Nothing is processed until you call `write()`, `to_arrow()`, `batches()` or `show()`.
Every method returns a new table or expression and leaves the original unchanged.

## Opening files

#### `read(path, *, chunk_size=None, **options)`

Opens a file and returns a [table](#tables). The format comes from the extension.

```python
data = gpp.read("orders/*.csv", types={"zip": str})
```

| Parameter | Meaning |
|---|---|
| `path` | A file, a list of files, a pattern such as `"logs/*.csv"`, or a folder. Several files are read as one table, and their column names must match. |
| `chunk_size` | Bytes read at a time, as a number or like `"16MB"`. It affects speed and memory, not the result. If you leave it out, a good size is found while processing. If you set it, it is kept. |
| `separator` | CSV and TSV only. The character between cells. |
| `types` | CSV, TSV and JSONL only. A dict from column name to `int`, `float`, `str` or `bool`. JSONL also takes lists such as `list[str]`. |
| `headers` | SEG-Y only. A dict from column name to the first byte (from 1) of a trace header: `{"inline": 9}`. Use `(29, 2)` for a 2-byte integer. |

| Format | Extensions | Columns |
|---|---|---|
| Parquet, CSV, JSONL | `.parquet`, `.csv`, `.tsv`, `.jsonl`, `.ndjson`, `.json` (one JSON object per line) | Those in the file |
| Images | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif` | `path`, `width`, `height`, `image`. One row per file. |
| Audio | `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus` | `path`, `sample_rate`, `channels`, `seconds`, `audio`. One row per file. |
| Packets | `.pcap`, `.pcapng` | One row per packet |
| Lidar | `.las`, `.laz` | `x`, `y`, `z`, `intensity`, `classification` and the other fields of the file's point format. One row per point. LAZ needs `gpuprep[lidar]`. |
| Seismic | `.sgy`, `.segy` | Trace headers and `samples` (an array). One row per trace. Every trace must have the same number of samples. |
| DNA reads | `.fastq`, `.fq`, `.fastq.gz`, `.fq.gz` | `name`, `description`, `sequence`, `quality`, `mean_quality`. One row per read. |
| Web archives | `.warc`, `.warc.gz` | `type`, `url`, `date`, `record_id`, `content_type`, `ip_address`, `payload_type`, `headers`, `http_status`, `http_content_type`, `http_headers`, `body`. One row per record. |

#### `help()`

Prints how to open files and the overall steps, in Korean.

## Tables

The methods of the object returned by `read()`.

### Viewing

#### `Dataset.columns`

List of column names.

#### `Dataset.show(rows=5)`

Prints the first rows.

#### `Dataset.head(rows=5)`

Keeps the first rows. Reading stops once they are found.

#### `Dataset.help(column=None)`

Prints runnable examples that use the column names of this table, or examples for one column. In Korean.

### Rows and columns

#### `Dataset.filter(condition)`

Keeps the rows where the condition is true. Rows where it is null are dropped.

```python
data.filter((col("price") > 0) & ~col("name").is_null())
```

#### `Dataset.select(*names, **exprs)`

Keeps only these columns. Keyword arguments create new ones. In an expression, a plain string is text, not a
column name: write `x=col("a")`, not `x="a"`.

```python
data.select("name", total=col("price") * col("count"))
```

#### `Dataset.with_columns(**exprs)`

Adds or replaces columns and keeps the rest. An aggregation inside the expression is the value for the whole
table, which takes one more pass over the input.

```python
data.with_columns(x=(col("x") - col("x").mean()) / col("x").std())
```

#### `Dataset.drop(*names)`

Removes columns.

#### `Dataset.rename(names)`

Renames columns: `rename({"old": "new"})`.

#### `Dataset.drop_nulls(*columns)`

Removes rows with a null in any of these columns. Without arguments, checks all columns.

#### `Dataset.drop_duplicates(*columns)`

Keeps the first of the rows that have the same values in these columns. Without arguments, compares all
columns. Nulls are equal to each other.

#### `Dataset.explode(column)`

Turns each item of a list column into its own row, repeating the other columns. An empty or null list
keeps one row with a null.

#### `Dataset.blocks(column, length, *, between=None)`

Joins the lists of integers in `column` across rows and cuts them into arrays of `length`. The result has only
this column. `between` is an integer placed between rows, such as an end-of-text token. Values left over at
the end are dropped. Remove null lists with `drop_nulls()` first. A null item inside a list is also an error.

```python
data.select(ids=col("text").tokenize("tokenizer.json")).blocks("ids", 1024, between=0)
```

### Grouping

#### `Dataset.group_by(*keys)`

Groups rows with the same values in these columns. Follow it with `agg()`, which gives one row per group.

```python
data.group_by("city").agg(orders=gpp.count(), sales=col("price").sum())
```

#### `Dataset.agg(**exprs)`

Reduces the whole table to one row. See [aggregation](#aggregation).

### Order and sampling

#### `Dataset.sort(*keys, descending=False)`

Sorts by these columns. `descending` is `True`, or a list of the columns to sort from the largest. Equal rows
keep their order, and nulls always come last.

#### `Dataset.shuffle(seed=0)`

Shuffles all rows. The same seed gives the same order.

#### `Dataset.sample(fraction, seed=0)`

Keeps about this fraction of the rows, chosen at random. The order does not change.

#### `Dataset.split(*fractions, seed=0, by=None)`

Splits the rows at random into separate tables. What remains becomes the last table.

```python
train, valid, test = data.split(0.8, 0.1)
```

With `by="user"`, rows with the same `user` always go to the same table.

### Combining

#### `Dataset.join(other, on, how='inner')`

Adds the columns of the rows of `other` that have the same values in `on`, a column name or a list of names.
`how="inner"` drops rows without a match, and `"left"` keeps them with nulls. Several matches give several
rows. It is faster when `other` is the smaller table.

#### `Dataset.concat(*others)`

Appends the rows of other tables. The column names must match, in any order.

#### `Dataset.encode(*columns)`

Replaces text with numbers from 0, in the order of the values. Nulls stay null.

#### `Dataset.categories(column)`

One row for each value of the column, with its `encode()` number in `<column>_code`. Save it to give the same
numbers to other data with `join()`.

### Saving

#### `Dataset.write(path, *, progress=True, overwrite=False, device='auto', ram=None, vram=None, resume=True)`

Processes everything and saves it as `.parquet`, `.csv` or `.jsonl` (`.ndjson`).

| Parameter | Meaning |
|---|---|
| `progress` | Show the progress display. Below the bars is the current throughput of reading, processing and saving, marked `Optimizing...` while the speed is being tuned. |
| `overwrite` | Replace an existing file. Otherwise an existing file is an error. |
| `device` | `"cpu"`, `"gpu"` or `"auto"`. The result is the same. `"auto"` uses the GPU if there is one, except for work that is faster on the CPU, such as small files and audio. |
| `ram`, `vram` | Memory targets such as `"4GB"`. By default, up to half of the free RAM and the free VRAM. Rows that do not fit in RAM go to temporary files next to `path`. |
| `resume` | If the work is interrupted, keep what is done in `<path>.partial` and continue when the same code runs again. |

![The progress display of write()](images/run.gif)

#### `Dataset.to_arrow(*, progress=True, device='auto', ram=None, vram=None)`

Returns the result as a `pyarrow.Table` instead of a file. The result must fit in memory.

#### `Dataset.batches(size, *, drop_last=False, shuffle=None, epochs=1)`

Yields `size` rows at a time as a dict of NumPy arrays, on the CPU. `drop_last=True` skips a smaller last batch.

```python
for batch in gpp.read("train.parquet").batches(256):
    images = batch["image"]
```

Give `shuffle` a seed to get the rows in shuffled order. `epochs` is how many times to go through the data, in a new order
each time. The next order is prepared while you use the current one.

```python
for batch in gpp.read("train.parquet").batches(256, shuffle=0, epochs=10):
    images = batch["image"]
```

## Expressions

### Creating expressions

#### `col(name)`

The column with this name.

#### `when(condition, then, otherwise=None)`

`then` where the condition is true, otherwise `otherwise`. Without `otherwise`, the value is null.

#### `array(*values)`

Puts several values into one list per row. Integers and floats together become floats.

#### `object(parts=None, /, **named)`

Puts several values into one object per row. Use a dict for keys that are not Python names.

```python
gpp.array(
    gpp.object(role="user", content=col("question")),
    gpp.object(role="assistant", content=col("answer")),
)
```

#### `row_number()`

The number of the row, from 0. After `filter()`, only the remaining rows are counted.

#### `random(seed=0, *columns)`

A random number from 0 up to but not including 1. The same seed gives the same numbers. With `columns`, rows
with the same values get the same number.

### Operators

| Operator | Meaning |
|---|---|
| `+` `-` `*` `/` | Arithmetic. `+` also joins text. `/` always gives a float. Integer overflow is an error. |
| `%` | Remainder with the sign of the divisor, as in Python. For integers, `x % 0` is null. |
| `**` | Power. Integers stay integers only when the exponent is an integer constant of 0 or more. |
| `==` `!=` `<` `<=` `>` `>=` | Comparison |
| `&` `\|` `~` | And, or, not. Put each comparison in parentheses. |
| `x[0]` `x[-1]` `x[:3]` | An item, or part, of a list or text |
| `x["key"]` | A value of an object. For JSON kept as text, the result is always text. |

If either side is null, the result of arithmetic and comparison is null.

### Missing values and conversion

#### `Expr.is_null()`

Whether the value is null.

#### `Expr.is_nan()`

Whether the value is NaN, the result of a calculation such as 0/0. NaN is not null.

#### `Expr.fill_null(value)`

Replaces nulls with a value or an expression.

#### `Expr.between(low, high)`

Whether the value is from `low` to `high`, both included.

#### `Expr.is_in(values)`

Whether the value is one of these.

#### `Expr.hash(buckets, seed=0)`

A number from 0 to `buckets - 1`. The same value always gets the same number. Different values may share one.

#### `Expr.to_int(bits=64)`

Converts to an integer of 8, 16, 32 or 64 bits. The part after the decimal point is dropped. Text is read as a
number: blanks and `NA` become null, and a value that cannot be read is an error.

#### `Expr.to_float(bits=64)`

Converts to a float. `to_float(32)` is usually enough for training. Text is read as in `to_int()`.

#### `Expr.to_text()`

Converts numbers, booleans and dates to text. Bytes are read as UTF-8, and rows that are not valid UTF-8 become missing.

### Math

| Method | Meaning |
|---|---|
| `Expr.abs()` | Absolute value |
| `Expr.sqrt()` | Square root. NaN for a negative number. |
| `Expr.log()`, `Expr.log2()`, `Expr.log10()` | Logarithm. `-inf` for 0, NaN for a negative number. |
| `Expr.log1p()` | Logarithm of 1 + x |
| `Expr.exp()` | e to the power of x |
| `Expr.sin()`, `Expr.cos()` | Sine and cosine of an angle in radians |
| `Expr.floor()`, `Expr.ceil()` | Rounds down, rounds up. A float stays a float. |

#### `Expr.round(digits=0)`

Rounds to this many decimal places. A value exactly in the middle goes to the even side, as in NumPy.

#### `Expr.clip(low=None, high=None)`

Limits values to the range. The bounds can be expressions.

### Text

With `regex=True`, the pattern follows Python's `re`. Lookahead, lookbehind and backreferences are not
supported.

#### `Expr.contains(text, *, regex=False)`

Whether the text contains this. On a list column, whether an item equals it.

#### `Expr.starts_with(text)`

Whether the text starts with this.

#### `Expr.ends_with(text)`

Whether the text ends with this.

#### `Expr.find(pattern, *, regex=False)`

The first matching text, or null if there is none.

#### `Expr.replace(old, new, *, regex=False)`

Replaces every match with `new`, which is used as written.

#### `Expr.split(separator)`

Splits text into a list.

#### `Expr.lower()`

Changes text to lower case.

#### `Expr.upper()`

Changes text to upper case.

#### `Expr.strip()`

Removes blanks and line breaks at both ends.

#### `Expr.length()`

Number of characters. On a list column, number of items.

#### `Expr.tokenize(tokenizer, *, special_tokens=True)`

A list of token IDs. `tokenizer` is the path of a `tokenizer.json` or a Hugging Face model name. Tokens are not
cut or padded; use `[:n]` or `pad()`. Runs on the CPU, and needs the `text` extra.

### Dates

#### `Expr.to_datetime(format=None, *, unit=None)`

Converts text or numbers to a time. Without `format`, reads forms such as `2024-01-31` and
`2024-01-31T09:30:00.123`. `format` is written as in Python's `strptime`. For numbers counted from 1970, `unit` is
`"s"`, `"ms"`, `"us"` or `"ns"`. Blanks and `NA` become null, and a value that cannot be read is an error.

```python
col("date").to_datetime("%m/%d/%Y")
```

| Method | Meaning |
|---|---|
| `Expr.date()` | The date without the time |
| `Expr.year()`, `Expr.month()`, `Expr.day()` | Year, month (1–12), day (1–31) |
| `Expr.weekday()` | Day of the week. Monday is 0. |
| `Expr.hour()`, `Expr.minute()`, `Expr.second()` | Hour (0–23), minute, second |

### Lists and arrays

For items, slices and keys, see [operators](#operators). `contains()` and `length()` are under [text](#text).

#### `Expr.join(separator)`

Joins a list of text into one text. Null items are skipped.

#### `Expr.pad(length, value=0)`

Makes every list of numbers an array of the same length. Short lists are filled with `value` at the end, and
long ones are cut.

### Images and audio

A file that cannot be decoded is an error. With `skip_broken=True` it becomes null.

#### `Expr.resize(width, height, *, crop=False, skip_broken=False)`

Decodes an image into an RGB array of shape `(height, width, 3)` with values from 0 to 255. The image is
stretched to fit. `crop=True` keeps the proportions and cuts off the sides.

```python
gpp.read("photos/**/*.jpg").select("path", x=col("image").resize(224, 224))
```

#### `Expr.resample(rate, *, seconds=None, skip_broken=False)`

Decodes audio into `rate` float32 values per second, mixed to one channel. With `seconds`, every result is an
array of the same length: long audio is cut, and short audio is filled with 0. Without it, the result is a list.

#### `Expr.mel(bands=80, *, window=None, step=None, rate=None)`

Turns audio of a fixed length into a log-mel spectrogram, a float32 array of shape `(frames, bands)`. `window` and
`step` are in samples; the defaults are 25 ms and 10 ms. `rate` is needed only for a saved column, not right after
`resample()`.

```python
col("audio").resample(16000, seconds=5).mel(80)
```

### Bytes and earlier rows

#### `Expr.size()`

Number of bytes.

#### `Expr.uint(at, size=1, *, order='big')`

Reads `size` bytes from position `at` as an unsigned integer. Null if the data is too short. `order` is `"big"` or
`"little"`.

#### `Expr.previous(*keys)`

The value in the previous row with the same `keys`. Null for the first one.

#### `Expr.latest(*keys)`

The most recent value that is not null, up to this row, among rows with the same `keys`.

### Aggregation

Inside `agg()`, these give one value per group. In `with_columns()`, `select()` and `filter()`, they give the value
for the whole table. Nulls are ignored unless noted.

| Method | Meaning |
|---|---|
| `count()` | Number of rows. Used as `gpp.count()`. |
| `Expr.sum()`, `Expr.mean()` | Sum, mean |
| `Expr.min()`, `Expr.max()` | Smallest value, largest value |
| `Expr.std()`, `Expr.var()` | Sample standard deviation and variance (divided by n − 1). Null for fewer than two values. |
| `Expr.median()` | Middle value, or the mean of the middle two |
| `Expr.quantile(at)` | Value at this position from 0 to 1, interpolated as in NumPy |
| `Expr.n_unique()` | Number of different values |
| `Expr.first()`, `Expr.last()` | Value of the first or last row, even if it is null |
| `Expr.list()` | All values as a list in row order, including nulls |

## Errors

All errors inherit from `GPUPrepError`. Messages are in Korean and say what is wrong and how to fix it.

| Error | When |
|---|---|
| `ExpressionError` | A wrong expression, or types that do not fit |
| `UnknownColumnError` | The column does not exist |
| `OptionError` | A wrong setting. Also a `ValueError`. |
| `FileFormatError` | The format is not supported, or the file is damaged |
| `MissingFileError` | The input file does not exist. Also a `FileNotFoundError`. |
| `GpuError` | The GPU cannot be used, or its memory is not enough |
| `TruncatedFileWarning` | A warning: the file ends in the middle of a record. All complete records are read. |
