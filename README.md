# DAI 0.1B — GitHub Actions training (six-hour sessions)

این نسخه‌ی پروژه، دانلود/آماده‌سازی دیتاست‌ها، ساخت tokenizer، توکنایز هر سه مرحله و آموزش را داخل GitHub Actions اجرا می‌کند. روی runner استاندارد Ubuntu و فقط با CPU اجرا می‌شود. هر اجرای workflow حداکثر ۶ ساعت است و در پایان، چک‌پوینت ذخیره می‌شود تا با اجرای دستی بعدی از همان مرحله و همان گام ادامه دهد.

## تنظیم مراحل

- `stage1`: دقیقاً **10,000 optimizer steps**.
- `stage2`: **100,000 optimizer steps**.
- `stage3`: **20,000 optimizer steps**.
- اندازه‌ی مدل تغییر نکرده است: **99,958,400 پارامتر**.
- تنظیم CPU روی runner استاندارد GitHub برابر 4 thread است.

## راه‌اندازی

1. محتویات ZIP پروژه را در ریشه‌ی repository قرار بده و روی branch پیش‌فرض push کن. فایل workflow باید دقیقاً اینجا باشد: `.github/workflows/train-dai.yml`.
2. از تب **Actions**، workflow با نام **DAI 0.1B - Manual 6-Hour Training** را باز کن.
3. گزینه‌ی **Run workflow** را بزن. برای اجرای معمولی، `start_fresh` باید خاموش باشد.
4. اگر برای دانلود دیتاست‌ها به توکن Hugging Face نیاز داری یا می‌خواهی محدودیت درخواست‌های ناشناس کمتر شود، یک repository secret با نام `HF_TOKEN` بساز. این secret اجباری نیست.
5. پس از پایان هر جلسه، همین workflow را دوباره دستی اجرا کن. وضعیت قبلی به شکل خودکار بازیابی می‌شود.

Workflow عمداً خودش را بی‌نهایت dispatch نمی‌کند؛ برای کنترل تعداد اجراها و مصرف منابع، اجرای بعدی دستی آغاز می‌شود.

## رفتار هر اجرا

ترتیب pipeline در هر job:

1. بازیابی Cache قبلی یا چک‌پوینت پشتیبان از GitHub Release.
2. دریافت/اعتبارسنجی تمام دیتاست‌های فعال و مجاز در `configs/datasets.yaml`.
3. ساخت یا استفاده‌ی مجدد از tokenizer مشترک 32,768 توکنی.
4. ساخت یا بازیابی کش‌های باینری توکنایزشده برای هر سه stage.
5. ادامه‌ی اولین stage ناتمام با زمان امن باقی‌مانده.
6. ذخیره‌ی Cache و انتشار چک‌پوینت کامل برای اجرای بعدی.

اگر دریافت دیتاست و tokenization در اولین اجرا تمام زمان امن را مصرف کند، همان اجرا داده‌ها و tokenizer را ذخیره می‌کند و اجرای بعدی از Stage 1 شروع می‌شود. اگر هنوز زمان کافی باشد، آموزش در همان job آغاز می‌شود. تمام این مراحل داخل یک workflow واحد انجام می‌شوند.

## محدودیت ۶ ساعت و زمان ذخیره‌سازی

- `timeout-minutes: 360` سقف سخت job است.
- کد حدود ۳۰ دقیقه از سقف را برای ذخیره‌ی Cache، آپلود چک‌پوینت و انتشار مدل رزرو می‌کند. زمان واقعی آموزش کمتر از ۶ ساعت خواهد بود و به مدت دانلود، نصب و tokenization بستگی دارد.
- checkpointها در مرز امن optimizer step و به‌صورت دوره‌ای ذخیره می‌شوند. اگر job سیگنال توقف دریافت کند، trainer بعد از پایان accumulation جاری checkpoint را ذخیره می‌کند.

## ادامه‌ی دقیق آموزش و ماندگاری

دو لایه برای بازیابی وجود دارد:

### 1. GitHub Actions Cache (مسیر سریع)

این مسیر پوشه‌های `data/processed/`، `data/tokenizer/`، `data/tokenized/`، فایل revision دیتاست‌ها و کل `checkpoint/` را نگه می‌دارد. پوشه checkpoint شامل وزن مدل، وضعیت کامل AdamW، scheduler و RNG است؛ پس در صورت بازیابی Cache، آموزش با optimizer state کامل ادامه می‌یابد.

Cache پیش‌فرض GitHub برای هر repository سقف 10 GB دارد و ورودی‌هایی که بیش از 7 روز استفاده نشوند ممکن است حذف شوند. Cacheهای تازه با کلید نسخه‌دار ساخته می‌شوند و GitHub هنگام عبور از سقف، Cacheهای قدیمی‌تر را حذف می‌کند.

### 2. GitHub Release (پشتیبان پایدار با optimizer کامل)

اگر Cache پیدا نشود یا منقضی شده باشد، pipeline آخرین Release با tag زیر را بررسی می‌کند:

`dai-0.1b-training-state`

این Release شامل آخرین checkpoint کامل `.pt`، tokenizer، metadata و revision دیتاست‌هاست. برخلاف Artifact سبک، فایل checkpoint **optimizer moments را هم نگه می‌دارد**؛ بنابراین ادامه آموزش از نظر step و وضعیت AdamW دقیق‌تر حفظ می‌شود.

نام همه‌ی دارایی‌ها، از جمله فایل وضعیت، نسخه‌دار است. pipeline ابتدا checkpoint، tokenizer و metadata را آپلود می‌کند و فایل وضعیت همان اجرا را در پایان منتشر می‌کند. هنگام بازیابی، جدیدترین فایل وضعیت معتبر بر اساس زمان انتشار انتخاب می‌شود؛ بنابراین به جای بازنویسی یک `state.json` ثابت، اشاره‌گرهای نسخه‌دار نگهداری می‌شوند و دارایی‌های قدیمی بعد از انتشار موفق نسخه‌ی تازه پاک می‌شوند. هر فایل Release باید زیر 2 GiB باشد و pipeline قبل از آپلود اندازه checkpoint را کنترل می‌کند.

هنگام بازیابی از Release، خود checkpoint کامل بازیابی می‌شود؛ اما اگر Cache داده‌ها در دسترس نباشد، دیتاست‌ها و فایل‌های tokenized باید دوباره آماده شوند. revisionهای ثبت‌شده‌ی Hugging Face برای ثابت ماندن داده‌ی آموزش بازیابی می‌شوند.

## وزن نهایی

پس از تکمیل Stage 3، مدل به‌صورت FP16 در `github_output/final_model/model.safetensors` صادر می‌شود و workflow آن را در Release زیر منتشر می‌کند:

`dai-0.1b-final`

همراه وزن‌ها، `config.json`، `tokenizer.json`، `tokenizer_meta.json` و `dataset_revisions.json` نیز ذخیره می‌شوند. انتشار Release فقط هنگام اجرا روی branch پیش‌فرض انجام می‌شود.

## شروع از صفر

در صفحه‌ی Run workflow گزینه‌ی `start_fresh=true` را فقط وقتی انتخاب کن که واقعاً می‌خواهی آموزش را از ابتدا شروع کنی. این گزینه Cache قبلی را بازیابی نمی‌کند و دارایی‌های Release مربوط به وضعیت آموزش را پاک می‌کند. Release نهایی مدل قبلی تا زمان انتشار مدل جدید باقی می‌ماند.

برای ادامه‌ی معمولی، `start_fresh` باید خاموش باشد. فایل‌های `configs/model.yaml`، `configs/stages.yaml` و `configs/datasets.yaml` را وسط کار تغییر نده؛ تغییر تنظیمات با چک‌پوینت موجود سازگار نخواهد بود.

## ساختار خروجی مهم

```text
.github/workflows/train-dai.yml
scripts/run_pipeline.py
configs/
  datasets.yaml
  model.yaml
  stages.yaml
dai/
  data.py
  tokenizer.py
  trainer.py
main.py
train.py

data/
  processed/
  tokenizer/
  tokenized/
  dataset_revisions.json

checkpoint/
  stage1/latest.pt
  stage2/latest.pt
  stage3/latest.pt

github_output/
  training_state/     # فایل‌های نسخه‌دار برای Release بازیابی
  final_model/        # وزن نهایی Stage 3
```

## منابع runner و هزینه

Runner استاندارد `ubuntu-24.04` برای repository عمومی در حال حاضر 4 CPU، 16 GB RAM و 14 GB SSD دارد؛ این runner همان سرور محلی 8 هسته‌ای نیست. استفاده از runner استاندارد در repository عمومی رایگان است؛ در repository خصوصی، محدودیت دقیقه‌های included plan اعمال می‌شود. سقف اجرای هر job همچنان 6 ساعت است.

پوشه `data/` در این workflow سقف 8 GiB دارد تا برای checkpoint و فایل‌های موقت runner فضا باقی بماند. اگر repository عمومی باشد، خروجی Release و دیتاست/مدل‌هایی که در آن منتشر می‌کنی عمومی خواهند بود؛ اطلاعات خصوصی یا دیتاست‌هایی را که حق انتشارشان را نداری وارد این repository نکن.

## مجوز دیتاست‌ها

فقط منابعی دانلود می‌شوند که در `configs/datasets.yaml` فعال باشند و `license_confirmed: true` داشته باشند. برچسب مجوز در کارت Hugging Face به‌تنهایی لزوماً مجوز داده‌های upstream یا انتشار وزن‌های آموزش‌دیده را حل نمی‌کند؛ شرایط هر منبع را قبل از استفاده‌ی عمومی یا تجاری جداگانه بررسی کن.
