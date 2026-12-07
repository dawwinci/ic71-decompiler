# ic71-decompiler — PHP 7.1 ionCube Opcode Decompiler

Rebuilds readable PHP source from the opcode-dump JSON that `ic71dump` produces
for an ionCube-encoded PHP 7.1 module. The tool walks the Zend control-flow
graph and renders a best-effort `.php` file: classes, methods, functions,
conditionals, loops, `foreach`, `switch`, calls, arrays, `isset`/`empty`, and
the common expression forms.

It is for code recovery, migration, and auditing of encoded modules **you own,
maintain, or are authorized to analyze**.

## Why PHP 7.1 specifically

The decompiler consumes opcodes by name (`ZEND_ASSIGN`, `ZEND_JMPZ`, …), so it
is largely version-independent, but two things are tied to the dump's PHP
version and are calibrated for **7.1** here:

- the `isset`/`empty` flag masks and the `ISSET_ISEMPTY_VAR` fetch-type bits
  (`Zend/zend_compile.h`), and
- the set of functions PHP binds at compile time to a dedicated opcode
  (`strlen`, `defined`, the `is_*` type checks, …), which `tools/roundtrip.py`
  treats as equivalent to the generic call.

Dumps from 7.2–7.4 differ in opcode numbering and a few struct offsets, so they
are produced by the matching `ic7x` dumper; this decompiler then reads them the
same way, but the two lists above would need the constants for that version.

## How faithful is it

`tools/roundtrip.py` is the objective measure. It re-dumps the decompiled
output with the same PHP and compares, opline by opline, against the original
dump. Temp-slot renumbering, dropped no-ops, and the compile-time call-form
spellings are normalised; everything else must match.

On the two reference inputs:

| input | units | exact | equivalent | differ |
|-------|------:|------:|-----------:|-------:|
| `ic_formula_test` (synthetic) | 9 | 8 | 1 | 0 |
| `contacts` (real OpenCart model) | 113 | 25 | 88 | 0 |

"Equivalent" means the recompiled opcodes are identical after accounting for
documented, non-semantic differences:

- **undecoded ASSIGN source operand in the dump** — ionCube biases the VAR/TMP
  slot that `ZEND_ASSIGN` and the compound assignments (`.=`, `+=`, …) read.
  The decompiler binds each assignment to the value its preceding opline
  actually produced (`engine._bind_assign_sources`), which is what plain PHP
  7.1 always emits.
- **PHP compile-time special-function inlining** — `is_array($x)` etc. compile
  to one opcode when the callee is bound at compile time; an encoded file keeps
  the generic call. Same program.
- **named foreach key the compiler kept anonymous** — `foreach ($x as $k => $v)`
  must name the key in source, whereas the encoder used the key temporary
  directly. The recompile has one extra `ZEND_ASSIGN` per such loop.

There are **no** unexplained opcode differences on either reference input.

## Requirements

- Python 3.10+
- An opcode dump from a PHP 7.1 / ionCube target (see the `ic71dump` project)

No third-party Python packages are needed.

## Usage

```bash
# decode a whole dump
python cfg_decompiler.py contacts.opcodes.json -o contacts_decoded.php

# only units whose name contains some text
python cfg_decompiler.py contacts.opcodes.json -o out.php --focus Contacts

# label mode, when structured reconstruction is not clean enough
python cfg_decompiler.py contacts.opcodes.json -o out.php --mode labels

# print to stdout instead of writing a file
python cfg_decompiler.py contacts.opcodes.json
```

### Verifying a result

```bash
# 1. dump the encoded file            -> original.opcodes.json   (ic71dump)
# 2. decompile it                     -> recovered.php           (this tool)
# 3. dump recovered.php               -> recovered.opcodes.json  (ic71dump)
# 4. compare
python tools/roundtrip.py original.opcodes.json recovered.opcodes.json -v
```

Exit status is 0 only when every unit is exact or documented-equivalent.

## Project layout

- `cfg_decompiler.py` — command-line entry point
- `decompiler_core/engine.py` — opcode / control-flow reconstruction
- `decompiler_core/render.py` — PHP rendering helpers
- `decompiler_core/utils.py` — name, literal, and formatting helpers
- `tools/roundtrip.py` — opcode-level fidelity verifier

## Notes

This is a best-effort decompiler, not a perfect source restorer. Jump targets
come straight from the dump: `ic71dump` resolves ionCube's lazily-biased jump
operands with the loader's own remapper before serialising, so the decompiler
trusts them rather than re-guessing control flow from opcode patterns. Review
generated PHP by hand, especially around dynamic calls and any
license/protection logic.
