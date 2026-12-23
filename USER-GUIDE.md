# User Guide / ব্যবহারকারীর গাইড

**English first, then Bangla.** The same guide is built into the app:
press **User guide** at the top, or **Guided tour** to be walked through it.

---

## English

### How to start

1. Open the live demo: https://almamud-saif.github.io/bilingual-digit-recognizer/ — or double-click **`START-DIGIT-RECOGNIZER.bat`** to run it on your own computer.
2. Nothing needs to be installed beyond the Python already on the computer.
3. Press **বাংলা** at the top to switch everything to Bangla.

### Draw and recognise

1. Draw **one digit**, big and clear, in the box — Bangla (০–৯) or English (0–9).
2. Lift the pen. The **prediction**, **top 3 guesses** and the
   **closest training images** appear by themselves. There is no Run button.
3. The small 28×28 preview shows exactly what the model sees: your digit
   cropped, centred and shrunk.
4. Made a mistake? **Undo stroke** removes the last line, **Clear** starts
   over. You can also **upload an image** of a digit instead of drawing.

### Teach it your handwriting

1. If the prediction is wrong, tap the **correct digit** in the teach grid.
2. Your drawing is saved on this computer (`data/learned.json`) and joins
   the training set immediately.
3. Teach a few examples of each digit and it will recognise your style
   much better. This is the fastest way to improve accuracy.

### Honest expectations

The original dataset has only 21 images per digit, so expect roughly
**7 out of 10** correct at first. Similar-looking digits (for example
বাংলা ৭ and English 7) are the most common confusion. Teaching fixes
exactly those cases.

---

## বাংলা

### কীভাবে শুরু করবে

1. **`START-DIGIT-RECOGNIZER.bat`**-এ double-click করো। Browser নিজে থেকেই খুলবে।
2. Computer-এ থাকা Python ছাড়া কিছু install করতে হবে না।
3. উপরে **English** চাপলে সব English হয়ে যাবে।

### আঁকো আর চেনো

1. Box-এর ভিতরে বড় করে স্পষ্টভাবে **একটা digit** আঁকো — বাংলা (০–৯) বা English (0–9)।
2. কলম তোলো। **Prediction**, **top 3 guess** আর **সবচেয়ে কাছের training
   ছবি** নিজে নিজেই আসবে। Run button নেই।
3. ছোট 28×28 preview টা দেখায় model ঠিক কী দেখছে: তোমার digit crop করে,
   মাঝখানে এনে ছোট করা।
4. ভুল হলে **শেষ দাগ বাদ দাও** দিয়ে শেষ লাইনটা মোছো, **মুছে ফেলো** দিয়ে
   নতুন করে শুরু করো। আঁকার বদলে digit-এর **ছবি upload** করেও চেনা যায়।

### তোমার হাতের লেখা শেখাও

1. Prediction ভুল হলে teach grid-এ **ঠিক digit টায়** tap করো।
2. তোমার আঁকাটা এই computer-এই save হয় (`data/learned.json`) আর সঙ্গে
   সঙ্গে training set-এ যোগ হয়।
3. প্রতিটা digit-এর কয়েকটা করে example শেখালে তোমার লেখার ধরন অনেক
   ভালো চিনবে। Accuracy বাড়ানোর এটাই সবচেয়ে দ্রুত উপায়।

### সৎ প্রত্যাশা

আসল dataset-এ প্রতি digit-এ মাত্র 21টা ছবি, তাই শুরুতে মোটামুটি
**10টার মধ্যে 7টা** ঠিক আশা করো। দেখতে কাছাকাছি digit (যেমন বাংলা ৭
আর English 7) সবচেয়ে বেশি গুলিয়ে যায়। শেখালে ঠিক এই ভুলগুলোই ঠিক হয়।

![App screenshot](screenshots/app.png)

Developed by **Md. Al Mamud**
