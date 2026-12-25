# Data cleaning feature

Ask in chat, for example "Clean the data", "Remove rows with missing values" or "Fill the missing values".

| Option | Default | Effect |
|---|---|---|
| trim_whitespace | on | Trims text; blank text becomes missing |
| remove_duplicates | on | Removes repeated rows after trimming |
| missing | keep | `drop_rows`, or `fill` with median (numbers) or most frequent value |

The defaults apply to general "clean" requests. The agent prepares a copy; your data changes only when you press
**Apply cleaned data**. **Restore original data** undoes it. Nothing is written to your CSV.

## Interview points
- **Why preview first?** A model's choice should not silently change data.
- **Is filling safe?** Not always. It can distort statistics, and on the sales sample a filled Cost or
  Profit may no longer satisfy Profit = Revenue - Cost. That is why the default is to keep missing values.
- **Privacy:** cleaned rows and fill values are never sent to Groq.
