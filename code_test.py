import tkinter as tk
from tkinter import filedialog
from PIL import Image

# Create and immediately hide the root tkinter window
root = tk.Tk()
root.withdraw()

# Open the file selection dialog
file_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[("Image files", "*.png *.jpg *.jpeg *.gif *.bmp")]
)

if file_path:
    img = Image.open(file_path)
    print(f"Loaded: {file_path} ({img.size})")
    img.show()
else:
    print("No image selected.")
