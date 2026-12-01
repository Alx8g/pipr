export function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return 'unknown size';
  if (bytes === 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const digits = unit === 0 || value >= 10 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[unit]}`;
}

export function formatPercent(value) {
  const rounded = value >= 10 ? Math.round(value).toString() : value.toFixed(1);
  return rounded.endsWith('.0') ? rounded.slice(0, -2) : rounded;
}

export function compressionLine(rawBytes, archiveBytes) {
  if (!Number.isFinite(rawBytes) || !Number.isFinite(archiveBytes) || rawBytes <= 0 || archiveBytes >= rawBytes) return '';
  const ratio = rawBytes / archiveBytes;
  if (ratio >= 100) {
    const rounded = ratio >= 1000 ? Math.round(ratio).toLocaleString('en-US') : formatPercent(ratio);
    return `${formatBytes(rawBytes)} original, ${formatBytes(archiveBytes)} archive, ${rounded}x smaller`;
  }
  const change = ((rawBytes - archiveBytes) / rawBytes) * 100;
  const percent = change < 0.1 ? '<0.1' : formatPercent(change);
  return `${formatBytes(rawBytes)} original, ${formatBytes(archiveBytes)} archive, ${percent}% smaller`;
}
