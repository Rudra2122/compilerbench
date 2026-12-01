import { describe, expect, it } from "vitest";
import { configLabel, fmt, histograms, median, pct, scale } from "./stats";

describe("stats helpers", () => {
  it("formats numbers and missing values", () => {
    expect(fmt(1.23456)).toBe("1.235");
    expect(fmt(52240.58)).toBe("52,241");
    expect(fmt(null)).toBe("–");
    expect(pct(0.0512)).toBe("5.1%");
  });

  it("builds overlaid histograms on a shared range", () => {
    const { lo, hi, counts } = histograms([[1, 1, 2], [3, 3]], 2);
    expect(lo).toBe(1);
    expect(hi).toBe(3);
    expect(counts[0]).toEqual([2 / 3, 1 / 3]);
    expect(counts[1]).toEqual([0, 1]);
  });

  it("handles empty input", () => {
    expect(histograms([null, []]).counts).toEqual([null, null]);
    expect(median([])).toBeNull();
  });

  it("computes medians and scales", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
    expect(scale(0, 10, 0, 100)(5)).toBe(50);
    expect(scale(5, 5, 0, 100)(5)).toBe(0);
  });

  it("labels configs", () => {
    expect(configLabel({ backend: "onnxruntime", threads: "1T", x: null })).toBe("onnxruntime · 1T");
  });
});
