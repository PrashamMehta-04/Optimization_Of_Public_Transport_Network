import re
with open("algorithms.py", "r") as f:
    code = f.read()

# Replace dist calculation with 1e-6 for the Hyper Hub edges
code = re.sub(
    r'dist = \(\n\s*np\.sqrt\(\(np\.mean\(lats\) - t_lat\) \*\* 2 \+ \(np\.mean\(lons\) - t_lon\) \*\* 2\) \+ 1e-6\n\s*\)',
    'dist = 1e-6',
    code
)

# And in edge addition, change best[2] (geo_dist) to 1e-6
code = re.sub(
    r'current_G\.add_edge\(best\[0\], best\[1\], weight=best\[2\]\)',
    'current_G.add_edge(best[0], best[1], weight=1e-6)',
    code
)

with open("algorithms.py", "w") as f:
    f.write(code)
