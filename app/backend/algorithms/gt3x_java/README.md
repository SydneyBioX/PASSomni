# Buffered GT3X decoder

Copyright © 2022, University of Oxford. Derived from the ActiPy 3.8.0 wheel's
`ActigraphReader.java` and `NpyWriter.java`. These sources and their compiled
classes are subject to the accompanying Academic Use Licence in LICENSE.md.
Original ActigraphReader source is retained under upstream/.

The changes are limited to buffering `activity.bin`/`log.bin` ZIP streams with a
1 MiB BufferedInputStream, and printing packet offset/type/length/time/checksum
before the existing checksum failure exit. Parsing, checksum checks, timestamps,
axis order, rounding, range interpretation, and NumPy serialization are unchanged.
The application preserves the exact upstream quality-control and nonwear calls.

Compiled classes target Java 8 and need a Java runtime, as the original ActiPy
reader does. Rebuild from this directory with:

    javac --release 8 -d . ActigraphReader.java NpyWriter.java

`gt3x_reader.py` enables these classes only with ActiPy 3.8.0 and exact known
upstream Java source hashes. Other versions or missing classes use the original
ActiPy reader. Checksum/decode failures are reported and never silently retried
through an alternative decoder.

Real-file evidence is retained in debug/results/buffered_gt3x/full.json and
 debug/reports/storage_performance.md. A 38,529,500-sample GT3X produced identical
770,703,626-byte NumPy output (SHA-256
5ab95dc39738ce9adb74180069363be601c6558772fc2f1226828cc45f684877).
