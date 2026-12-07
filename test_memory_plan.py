"""python3 test_memory_plan.py — the 16 GB M1 keeps its measured settings; bigger Macs get more."""
from inkling import memory_plan

model = 9_178_000_000  # in-RAM build, without mtp.safetensors
assert memory_plan(12_713_115_648, model) == (256, 1.5, 3)  # 16 GB M1 (measured values)
step, apc, entries = memory_plan(17_179_869_184, model)  # e.g. 24 GB Mac (~17-18 GB working set)
assert step == 512 and 2.5 < apc < 3.5 and entries >= 5, (step, apc, entries)
step, apc, entries = memory_plan(48 * 2**30, model)  # e.g. 64 GB Mac
assert step == 512 and apc > 30, (step, apc, entries)
print("ok")
