
"""
Persian-to-Python Assistant
Deterministic starter layer for common beginner Python requests.

This module generates Python examples from supported Persian requests.
It does not claim to translate arbitrary natural-language requests.
"""

from __future__ import annotations

import re
from core.tokenizer import normalize


_DIGIT_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)


def _clean(text: str) -> str:
    """Normalize Persian text and prepare it for matching."""
    text = normalize(str(text))
    text = text.translate(_DIGIT_MAP)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.lower()
    text = re.sub(r"[؟?!،,:؛.()\[\]{}]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def _result(code: str, description: str) -> dict:
    """Keep the output format compatible with the existing chat engine."""
    return {
        "text": (
            f"{description}\n\n"
            "```python\n"
            f"{code}\n"
            "```\n\n"
            "این کد با الگوی آموزشی ساخته شده است. "
            "برای درخواست‌های پیچیده‌تر، به مدل برنامه‌نویسی قوی‌تر نیاز است."
        ),
        "source": "python-template",
        "code": code,
    }


def generate_python(request: str) -> dict | None:
    """
    Convert supported beginner Persian requests into Python code.
    Return None when the request is not recognized.
    """

    q = _clean(request)

    if not q:
        return None

    # -------------------------------------------------
    # 1. جمع دو عدد
    # -------------------------------------------------

    if _contains(q, (
        "جمع دو عدد",
        "دو عدد را جمع",
        "دو عدد بگیره و جمع",
        "دو عدد بگیرد و جمع",\n        "دو عدد را بگیرد و جمع کند",\n        "دو عدد بگیرد و با هم جمع کند",
        "حاصل جمع",
        "جمع کردن دو عدد",
    )):
        return _result(
            '''a = float(input("عدد اول: "))
b = float(input("عدد دوم: "))

result = a + b

print("حاصل جمع:", result)''',
            "کد جمع دو عدد در Python:",
        )

    # -------------------------------------------------
    # 2. تفریق دو عدد
    # -------------------------------------------------

    if _contains(q, (
        "تفریق دو عدد",
        "دو عدد را از هم کم",
        "کم کردن دو عدد",
        "اختلاف دو عدد",
    )):
        return _result(
            '''a = float(input("عدد اول: "))
b = float(input("عدد دوم: "))

result = a - b

print("حاصل تفریق:", result)''',
            "کد تفریق دو عدد:",
        )

    # -------------------------------------------------
    # 3. ضرب دو عدد
    # -------------------------------------------------

    if _contains(q, (
        "ضرب دو عدد",
        "دو عدد را ضرب",
        "حاصل ضرب",
        "ضرب کردن دو عدد",
    )):
        return _result(
            '''a = float(input("عدد اول: "))
b = float(input("عدد دوم: "))

result = a * b

print("حاصل ضرب:", result)''',
            "کد ضرب دو عدد:",
        )

    # -------------------------------------------------
    # 4. تقسیم دو عدد
    # -------------------------------------------------

    if _contains(q, (
        "تقسیم دو عدد",
        "دو عدد را تقسیم",
        "حاصل تقسیم",
        "تقسیم کردن دو عدد",
    )):
        return _result(
            '''a = float(input("عدد اول: "))
b = float(input("عدد دوم: "))

if b == 0:
    print("تقسیم بر صفر امکان‌پذیر نیست")
else:
    print("حاصل تقسیم:", a / b)''',
            "کد تقسیم دو عدد:",
        )

    # -------------------------------------------------
    # 5. ماشین حساب
    # -------------------------------------------------

    if _contains(q, (
        "ماشین حساب",
        "چهار عمل اصلی",
        "جمع تفریق ضرب تقسیم",
        "ماشین‌حساب",
    )):
        return _result(
            '''a = float(input("عدد اول: "))
operator = input("عملگر (+، -، *، /): ").strip()
b = float(input("عدد دوم: "))

if operator == "+":
    result = a + b
elif operator == "-":
    result = a - b
elif operator == "*":
    result = a * b
elif operator == "/":
    if b == 0:
        result = "تقسیم بر صفر امکان‌پذیر نیست"
    else:
        result = a / b
else:
    result = "عملگر نامعتبر است"

print("نتیجه:", result)''',
            "کد ماشین حساب چهار عمل اصلی:",
        )

    # -------------------------------------------------
    # 6. میانگین
    # -------------------------------------------------

    if "میانگین" in q:
        return _result(
            '''numbers = []

count = int(input("تعداد اعداد: "))

for i in range(count):
    number = float(input(f"عدد {i + 1}: "))
    numbers.append(number)

if numbers:
    average = sum(numbers) / len(numbers)
    print("میانگین:", average)
else:
    print("هیچ عددی وارد نشده است")''',
            "محاسبه میانگین چند عدد:",
        )

    # -------------------------------------------------
    # 7. زوج و فرد
    # -------------------------------------------------

    if _contains(q, (
        "زوج و فرد",
        "زوج یا فرد",
        "عدد زوج",
        "عدد فرد",
        "زوج بودن",
    )):
        return _result(
            '''number = int(input("یک عدد وارد کنید: "))

if number % 2 == 0:
    print("عدد زوج است")
else:
    print("عدد فرد است")''',
            "تشخیص زوج یا فرد بودن عدد:",
        )

    # -------------------------------------------------
    # 8. فاکتوریل
    # -------------------------------------------------

    if _contains(q, ("فاکتوریل", "factorial")):
        return _result(
            '''n = int(input("یک عدد نامنفی وارد کنید: "))

if n < 0:
    print("عدد باید نامنفی باشد")
else:
    result = 1

    for i in range(2, n + 1):
        result *= i

    print("فاکتوریل:", result)''',
            "محاسبه فاکتوریل:",
        )

    # -------------------------------------------------
    # 9. تشخیص عدد اول
    # -------------------------------------------------

    if _contains(q, (
        "عدد اول",
        "اعداد اول",
        "اول بودن",
        "تشخیص عدد اول",
    )):
        return _result(
            '''n = int(input("یک عدد وارد کنید: "))

is_prime = n >= 2

for i in range(2, int(n ** 0.5) + 1):
    if n % i == 0:
        is_prime = False
        break

if is_prime:
    print("عدد اول است")
else:
    print("عدد اول نیست")''',
            "تشخیص اول بودن عدد:",
        )

    # -------------------------------------------------
    # 10. فیبوناچی
    # -------------------------------------------------

    if _contains(q, ("فیبوناچی", "دنباله فیبوناچی")):
        return _result(
            '''count = int(input("تعداد جمله‌ها: "))

a, b = 0, 1

for _ in range(max(0, count)):
    print(a, end=" ")
    a, b = b, a + b

print()''',
            "تولید دنباله فیبوناچی:",
        )

    # -------------------------------------------------
    # 11. معکوس کردن متن
    # -------------------------------------------------

    if _contains(q, (
        "معکوس رشته",
        "برعکس رشته",
        "برعکس یک متن",
        "رشته را برعکس",
        "معکوس کردن متن",
    )):
        return _result(
            '''text = input("یک متن وارد کنید: ")

reversed_text = text[::-1]

print("متن معکوس:", reversed_text)''',
            "معکوس کردن یک رشته:",
        )

    # -------------------------------------------------
    # 12. شمارش کلمات
    # -------------------------------------------------

    if _contains(q, (
        "تعداد کلمات",
        "شمارش کلمات",
        "کلمات متن",
        "تعداد کلمه",
    )):
        return _result(
            '''text = input("متن را وارد کنید: ")

words = text.split()

print("تعداد کلمات:", len(words))''',
            "شمارش تعداد کلمات متن:",
        )

    # -------------------------------------------------
    # 13. شمارش حروف
    # -------------------------------------------------

    if _contains(q, (
        "تعداد حروف",
        "شمارش حروف",
        "تعداد کاراکتر",
        "طول رشته",
    )):
        return _result(
            '''text = input("متن را وارد کنید: ")

print("تعداد کاراکترها:", len(text))''',
            "شمارش تعداد کاراکترهای متن:",
        )

    # -------------------------------------------------
    # 14. بررسی متن متقارن
    # -------------------------------------------------

    if _contains(q, (
        "متن متقارن",
        "کلمه متقارن",
        "پالین",
        "پالیندروم",
    )):
        return _result(
            '''text = input("متن را وارد کنید: ")

normalized = text.replace(" ", "").lower()

if normalized == normalized[::-1]:
    print("متن متقارن است")
else:
    print("متن متقارن نیست")''',
            "بررسی متقارن بودن متن:",
        )

    # -------------------------------------------------
    # 15. مرتب سازی لیست
    # -------------------------------------------------

    if _contains(q, (
        "مرتب سازی لیست",
        "لیست را مرتب",
        "مرتب کردن لیست",
        "مرتب‌سازی لیست",
    )):
        return _result(
            '''numbers = [8, 3, 10, 1, 5]

numbers.sort()

print("لیست مرتب‌شده:", numbers)''',
            "مرتب‌سازی اعداد لیست:",
        )

    # -------------------------------------------------
    # 16. بزرگترین عدد
    # -------------------------------------------------

    if _contains(q, (
        "بزرگترین عدد",
        "بیشترین عدد",
        "بزرگترین عضو لیست",
    )):
        return _result(
            '''numbers = [8, 3, 10, 1, 5]

if numbers:
    print("بزرگترین عدد:", max(numbers))
else:
    print("لیست خالی است")''',
            "پیدا کردن بزرگترین عدد:",
        )

    # -------------------------------------------------
    # 17. کوچکترین عدد
    # -------------------------------------------------

    if _contains(q, (
        "کوچکترین عدد",
        "کمترین عدد",
        "کوچکترین عضو لیست",
    )):
        return _result(
            '''numbers = [8, 3, 10, 1, 5]

if numbers:
    print("کوچکترین عدد:", min(numbers))
else:
    print("لیست خالی است")''',
            "پیدا کردن کوچکترین عدد:",
        )

    # -------------------------------------------------
    # 18. مجموع اعضای لیست
    # -------------------------------------------------

    if _contains(q, (
        "مجموع اعضای لیست",
        "جمع اعضای لیست",
        "جمع اعداد لیست",
        "مجموع اعداد لیست",
    )):
        return _result(
            '''numbers = [1, 2, 3, 4, 5]

total = sum(numbers)

print("مجموع:", total)''',
            "محاسبه مجموع اعضای لیست:",
        )

    # -------------------------------------------------
    # 19. فیلتر اعداد زوج
    # -------------------------------------------------

    if _contains(q, (
        "اعداد زوج لیست",
        "جدا کردن اعداد زوج",
        "فقط اعداد زوج",
    )):
        return _result(
            '''numbers = [1, 2, 3, 4, 5, 6]

evens = [
    number for number in numbers
    if number % 2 == 0
]

print("اعداد زوج:", evens)''',
            "جدا کردن اعداد زوج از لیست:",
        )

    # -------------------------------------------------
    # 20. جدول ضرب
    # -------------------------------------------------

    if _contains(q, (
        "جدول ضرب",
        "ضرب یک عدد از یک تا ده",
        "جدول ضرب یک عدد",
    )):
        return _result(
            '''number = int(input("عدد را وارد کنید: "))

for i in range(1, 11):
    print(f"{number} × {i} = {number * i}")''',
            "ساخت جدول ضرب:",
        )

    # -------------------------------------------------
    # 21. خواندن فایل
    # -------------------------------------------------

    if _contains(q, (
        "خواندن فایل",
        "محتوای فایل",
        "فایل متنی را بخوان",
    )):
        return _result(
            '''from pathlib import Path

file_path = Path("data.txt")

if file_path.exists():
    text = file_path.read_text(encoding="utf-8")
    print(text)
else:
    print("فایل پیدا نشد:", file_path)''',
            "خواندن محتوای فایل متنی:",
        )

    # -------------------------------------------------
    # 22. نوشتن در فایل
    # -------------------------------------------------

    if _contains(q, (
        "نوشتن در فایل",
        "داخل فایل بنویس",
        "ذخیره متن در فایل",
    )):
        return _result(
            '''from pathlib import Path

text = input("متن را وارد کنید: ")

file_path = Path("output.txt")
file_path.write_text(text, encoding="utf-8")

print("فایل با موفقیت ذخیره شد")''',
            "ذخیره متن در فایل:",
        )

    # -------------------------------------------------
    # 23. حلقه for
    # -------------------------------------------------

    if _contains(q, (
        "حلقه for",
        "حلقه فور",
        "از یک تا ده",
        "اعداد 1 تا 10",
        "اعداد یک تا ده",
    )):
        return _result(
            '''for number in range(1, 11):
    print(number)''',
            "نمونه حلقه for:",
        )

    # -------------------------------------------------
    # 24. حلقه while
    # -------------------------------------------------

    if _contains(q, (
        "حلقه while",
        "حلقه وایل",
        "حلقه تا زمانی",
    )):
        return _result(
            '''number = 1

while number <= 10:
    print(number)
    number += 1''',
            "نمونه حلقه while:",
        )

    # -------------------------------------------------
    # 25. ساخت تابع
    # -------------------------------------------------

    if _contains(q, (
        "تابع",
        "function",
    )) and _contains(q, (
        "بساز",
        "بنویس",
        "تعریف کن",
        "مثال",
    )):
        return _result(
            '''def calculate_square(number):
    """محاسبه مربع یک عدد."""
    return number ** 2


value = float(input("عدد را وارد کنید: "))

result = calculate_square(value)

print("مربع عدد:", result)''',
            "ساخت تابع در Python:",
        )

    # -------------------------------------------------
    # 26. ساخت کلاس
    # -------------------------------------------------

    if _contains(q, (
        "کلاس",
        "شیء گرا",
        "شیءگرا",
    )) and _contains(q, (
        "بساز",
        "بنویس",
        "مثال",
        "تعریف کن",
    )):
        return _result(
            '''class Person:
    def __init__(self, name):
        self.name = name

    def introduce(self):
        return f"سلام، من {self.name} هستم"


person = Person("علی")

print(person.introduce())''',
            "ساخت کلاس و شیء در Python:",
        )

    # -------------------------------------------------
    # 27. خوشامدگویی
    # -------------------------------------------------

    if _contains(q, (
        "خوشامد",
        "خوش آمد",
        "سلام",
    )) and _contains(q, (
        "تابع",
        "برنامه",
        "کد",
    )):
        return _result(
            '''def greet(name):
    return f"سلام {name}، خوش آمدی!"


user_name = input("نام شما: ")

print(greet(user_name))''',
            "ساخت برنامه خوشامدگویی:",
        )

    # -------------------------------------------------
    # درخواست پشتیبانی‌نشده
    # -------------------------------------------------

    return None
