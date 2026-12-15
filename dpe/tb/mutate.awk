# Applies one mutant of mutants.txt to the RTL: awk -v label=NAME -f mutate.awk mutants.txt nldpe.v > mutated.v
# Matching is literal text within one RTL line; an `old` that does not occur exactly once is an error.
FNR == 1 { file++ }
file == 1 {
    if ($1 == "mutant") { on = ($2 == label); found += on }
    else if (on && $1 == "-") { old[++n] = substr($0, 3) }
    else if (on && $1 == "+") { new[n] = substr($0, 3) }
    next
}
file == 2 {
    if (file_checked == 0 && !found) { print "mutate: no mutant " label > "/dev/stderr"; bad = 1; exit 1 }
    file_checked = 1
    line[++rows] = $0
    for (i = 1; i <= n; i++) {
        pos = index($0, old[i])
        if (pos) { hits[i]++; line[rows] = substr($0, 1, pos - 1) new[i] substr($0, pos + length(old[i])); $0 = line[rows] }
    }
}
END {
    if (bad) exit 1
    for (i = 1; i <= n; i++) if (hits[i] != 1) { printf "mutate: %s: '%s' occurs %d times in the RTL\n", label, old[i], hits[i] > "/dev/stderr"; exit 1 }
    for (r = 1; r <= rows; r++) print line[r]
}
