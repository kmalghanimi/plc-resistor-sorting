# PLC Conveyor Resistor Sorting

Machine Learning · Automation and Communications

The camera captures a resistor at the inspection station. The classifier sends **2 kΩ** to Box 1, **15 Ω** to Box 2, and routes rejected parts with the gate at its base position.

## Read the submission

- [Jupyter notebook](PLC_Resistor_Classification_Iteration_1.ipynb) shows image preparation, model training, figures, and executed evaluation.
- [PDF export](PLC_Resistor_Classification.pdf) contains the same notebook cells and outputs in print layout.
- [Training code](resistors_v2.py), [baseline training code](resistors.py), [conveyor software](conveyor_sorting_v3_auto_resume.py), and [ESP32 firmware](Servo1_Sorting/Servo1_Sorting.ino) are provided as standalone source.
- [Image archives](upload/) contain the development and two test batches.

## Reproduce the model

Install the dependencies from the repository root and select that Python environment as the notebook kernel. Open the notebook in VS Code or Jupyter and run its cells top to bottom.

```powershell
python -m pip install -r requirements.txt
```

The notebook exports `resistor_model_v2_notebook.joblib`. The standalone command below generates the filename expected by the live application.

```powershell
python resistors_v2.py train upload/two_resistors.zip
python resistors_v2.py test upload/test_new.zip --report test_results_v2.csv
```

V2 scored **18/19** on the initial batch and **26/40** before score cutoffs on the fresh captures. The live cutoffs yielded **35/40** on the same fresh batch used to choose them.

## Run the conveyor on the project hardware

Upload the ESP32 sketch using Arduino IDE with the ESP32Servo library installed. Set the serial port and camera name in the conveyor script to match the connected hardware. Close Serial Monitor, start the script, and use the interface to select the belt and target regions and calibrate the empty belt.

```powershell
python conveyor_sorting_v3_auto_resume.py --sort
```
