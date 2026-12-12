
import pickletools
from pathlib import Path

files = [
    "railguard_abnormality_model.pkl",
    "railguard_ai_model.pkl"
]

model_dir = Path(r"D:\RaiGaurd_AI\models")

for filename in files:

    path = model_dir / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not path.exists():
        print("File not found!")
        continue

    data = path.read_bytes()
    operations = list(pickletools.genops(data))

    for i, (opcode, argument, position) in enumerate(operations):

        if opcode.name == "STACK_GLOBAL":

            print(f"\nSTACK_GLOBAL at position {position}")

            start = max(0, i - 8)
            end = min(len(operations), i + 3)

            for j in range(start, end):

                op, arg, pos = operations[j]

                print(
                    f"{pos:6} | {op.name:20} | {arg}"
                )

print("\nInspection completed.")
