import os
import io
import re
import asyncio
import logging
import warnings
import urllib.request
warnings.filterwarnings('ignore')

import arabic_reshaper
from bidi.algorithm import get_display
from aiohttp import web as aio_web
from io import BytesIO
from datetime import datetime, timedelta

import yfinance as yf
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import mplfinance as mpf

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler,
    MessageHandler, filters, ContextTypes,
)

try:
    import sys
    import time
    import subprocess
    from bs4 import BeautifulSoup
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.chrome.service import Service as ChromeService
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    STOCKS_AVAILABLE = True
except ImportError:
    STOCKS_AVAILABLE = False

try:
    from tvDatafeed import TvDatafeed, Interval as TvInterval
    from PIL import Image as PILImage, ImageDraw as PILDraw
    QR_AVAILABLE = True
except ImportError:
    QR_AVAILABLE = False

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.environ["BOT_TOKEN"]

# ─────────────────────────────────────────────────────────────
# LANGUAGE SYSTEM
# ─────────────────────────────────────────────────────────────

USER_LANGUAGES: dict[int, str] = {}

def get_lang(context: ContextTypes.DEFAULT_TYPE) -> str:
    return context.user_data.get('lang', 'ar')

def set_lang(context: ContextTypes.DEFAULT_TYPE, lang: str):
    context.user_data['lang'] = lang

TRANSLATIONS = {
    # ── Main Menu ──
    'main_menu_msg': {
        'ar': (
            "🤖 *مرحباً بك في البوت المتكامل*\n\n"
            "اختر الخدمة التي تريدها:\n\n"
            "📈 * موجات الولفي* — فحص السوق السعودي\n"
            "📊 * المحلل الرقمي* — تقرير PDF شامل للسهم\n"
            "🔢 * القوة الرقمية الثلاثية* — تحليل الفواصل الشهري/الأسبوعي/اليومي"
        ),
        'en': (
            "🤖 *Welcome to the Integrated Bot*\n\n"
            "Choose a service:\n\n"
            "📈 *Wolfe Waves* — Saudi market scanner\n"
            "📊 *Digital Analyzer* — Full PDF stock report\n"
            "🔢 *Triple Digital Power* — Monthly/Weekly/Daily analysis"
        ),
    },
    # ── Wolfe ──
    'wolfe_welcome': {
        'ar': (
            "🎯 *فاحص موجات الولفي ويف — السوق السعودي*\n\n"
            "اختر الفاصل الزمني للفحص:\n\n"
            "⚠️ تنبيه: هذا بحث عن موجات الولفي ويف فقط، "
            "لا يجب الاعتماد عليه وقد يكون خطأ. "
            "يجب متابعة الحركة السعرية."
        ),
        'en': (
            "🎯 *Wolfe Wave Scanner — Saudi Market*\n\n"
            "Choose a timeframe to scan:\n\n"
            "⚠️ Warning: This scans for Wolfe Waves only. "
            "Results may be inaccurate. Always follow price action."
        ),
    },
    # ── Analyzer ──
    'analyzer_msg': {
        'ar': (
            "📊 *بوت المحلل الرقمي*\n\n"
            "أرسل *رقم الشركة* وسيتم إنشاء تقرير PDF شامل يشمل:\n"
            "• المؤشرات الفنية والرسوم البيانية\n"
            "• الأداء والمخاطر\n"
            "• الإيشيموكو ونماذج الشموع\n"
            "• مراجعة فنية شاملة\n\n"
            "_مثال: أرسل_ `2222` _للحصول على تقرير أرامكو_"
        ),
        'en': (
            "📊 *Digital Analyzer Bot*\n\n"
            "Send a *stock symbol* to generate a full PDF report including:\n"
            "• Technical indicators & charts\n"
            "• Performance & risk metrics\n"
            "• Ichimoku & candlestick patterns\n"
            "• Comprehensive technical review\n\n"
            "_Example: send_ `2222` _for Aramco report_"
        ),
    },
    # ── QR ──
    'qr_welcome': {
        'ar': (
            "🔢 *محلل القوة الرقمية الثلاثية*\n\n"
            "يحلل السهم على ثلاثة إطارات زمنية:\n"
            "📅 شهري | 📆 أسبوعي | 🗓 يومي\n\n"
            "اختر طريقة تحديد الشمعة البيعية:"
        ),
        'en': (
            "🔢 *Triple Digital Power Analyzer*\n\n"
            "Analyzes the stock on three timeframes:\n"
            "📅 Monthly | 📆 Weekly | 🗓 Daily\n\n"
            "Choose the bearish candle detection method:"
        ),
    },
    'qr_ticker_msg': {
        'ar': (
            "✅ تم اختيار الطريقة.\n\n"
            "أرسل الآن *رقم السهم أو اسمه* للتحليل:\n"
            "_مثال: `2222` أو `أرامكو`_"
        ),
        'en': (
            "✅ Method selected.\n\n"
            "Now send the *stock symbol or name* to analyze:\n"
            "_Example: `2222` or `Aramco`_"
        ),
    },
    # ── Buttons ──
    'btn_wolfe':           {'ar': "📈 موجات الولفي",            'en': "📈 Wolfe Waves"},
    'btn_analyzer':        {'ar': "📊 المحلل الرقمي",           'en': "📊 Digital Analyzer"},
    'btn_qr':              {'ar': "🔢 القوة الرقمية الثلاثية",  'en': "🔢 Triple Digital Power"},
    'btn_back_main':       {'ar': "🔙 رجوع للقائمة الرئيسية",  'en': "🔙 Back to Main Menu"},
    'btn_back':            {'ar': "🔙 رجوع",                    'en': "🔙 Back"},
    'btn_new_scan':        {'ar': "🔄 فحص جديد",               'en': "🔄 New Scan"},
    'btn_main_menu':       {'ar': "🏠 القائمة الرئيسية",        'en': "🏠 Main Menu"},
    'btn_analyze_another': {'ar': "📊 تحليل سهم آخر",           'en': "📊 Analyze Another"},
    'btn_qr_another':      {'ar': "🔢 تحليل سهم آخر",           'en': "🔢 Analyze Another"},
    'btn_method_normal':   {'ar': "1️⃣ عادي",                   'en': "1️⃣ Normal"},
    'btn_method_strict':   {'ar': "2️⃣ متشدد",                  'en': "2️⃣ Strict"},
    'btn_bullish':         {'ar': "📈 صاعد فقط",               'en': "📈 Bullish Only"},
    'btn_bearish':         {'ar': "📉 هابط فقط",               'en': "📉 Bearish Only"},
    'btn_both':            {'ar': "📊 الكل",                   'en': "📊 Both"},
    'btn_language':        {'ar': "🌐 اللغة",                   'en': "🌐 Language"},
    # ── TF filter prompt ──
    'tf_filter_prompt': {
        'ar': "⏱ الفاصل: *{lbl}*\n\nاختر الفلتر:",
        'en': "⏱ Timeframe: *{lbl}*\n\nChoose filter:",
    },
    # ── Scan messages ──
    'scanning': {
        'ar': "⏳ جاري فحص *{count}* سهم...\nالفاصل: *{tf}*\n\nيرجى الانتظار ⏳",
        'en': "⏳ Scanning *{count}* stocks...\nTimeframe: *{tf}*\n\nPlease wait ⏳",
    },
    'scan_complete': {
        'ar': "✅ *اكتمل الفحص — {tf}*\n\n",
        'en': "✅ *Scan Complete — {tf}*\n\n",
    },
    'bullish_count':  {'ar': "📈 ولفي صاعد: *{n}*\n",          'en': "📈 Bullish Wolfe: *{n}*\n"},
    'bearish_count':  {'ar': "📉 ولفي هابط: *{n}*\n",          'en': "📉 Bearish Wolfe: *{n}*\n"},
    'no_results':     {'ar': "\nلا توجد نتائج لهذا الفلتر.",   'en': "\nNo results for this filter."},
    'bullish_header': {'ar': "📈 *— نتائج الولفي الصاعد —*",   'en': "📈 *— Bullish Wolfe Results —*"},
    'bearish_header': {'ar': "📉 *— نتائج الولفي الهابط —*",   'en': "📉 *— Bearish Wolfe Results —*"},
    'scan_done':      {'ar': "🔄 *انتهى الفحص*",               'en': "🔄 *Scan Finished*"},
    # ── Wolfe result cards ──
    'wolfe_card_bullish': {
        'ar': (
            "رمز السهم: *{code}*\nالاسم : `{name}`\n"
            "الفاصل : `{tf}`\nآخر إغلاق : `{close}`\n"
            "قاع (5) : `{entry}`\nخط (1←4) : `{target}`\n"
            "النسبة : `{pct:+.1f}%`\nتاريخ (5) : `{date}`"
        ),
        'en': (
            "Symbol: *{code}*\nName: `{name}`\n"
            "Timeframe: `{tf}`\nLast Close: `{close}`\n"
            "Wave 5 Low: `{entry}`\nLine (1→4): `{target}`\n"
            "Return: `{pct:+.1f}%`\nWave 5 Date: `{date}`"
        ),
    },
    'wolfe_card_bearish': {
        'ar': (
            "رمز السهم: *{code}*\nالاسم : `{name}`\n"
            "الفاصل : `{tf}`\nآخر إغلاق : `{close}`\n"
            "قمة (5) : `{entry}`\nخط (1←4) : `{target}`\n"
            "النسبة : `{pct:+.1f}%`\nتاريخ (5) : `{date}`"
        ),
        'en': (
            "Symbol: *{code}*\nName: `{name}`\n"
            "Timeframe: `{tf}`\nLast Close: `{close}`\n"
            "Wave 5 High: `{entry}`\nLine (1→4): `{target}`\n"
            "Return: `{pct:+.1f}%`\nWave 5 Date: `{date}`"
        ),
    },
    # ── Processing ──
    'processing_qr': {
        'ar': "⏳ جاري تحليل القوة الرقمية الثلاثية لـ *{ticker}*...\nيرجى الانتظار 🔄",
        'en': "⏳ Analyzing Triple Digital Power for *{ticker}*...\nPlease wait 🔄",
    },
    'processing_pdf': {
        'ar': (
            "⏳ جاري تحميل وتحليل بيانات *{ticker}*...\n"
            "قد يستغرق ذلك حتى دقيقتين، يرجى الانتظار 🔄"
        ),
        'en': (
            "⏳ Loading and analyzing data for *{ticker}*...\n"
            "This may take up to 2 minutes, please wait 🔄"
        ),
    },
    'analysis_complete': {
        'ar': "✅ *اكتمل التحليل — {ticker}*",
        'en': "✅ *Analysis Complete — {ticker}*",
    },
    # ── Errors / retry ──
    'retry_qr':       {'ar': "أعد إدخال رمز السهم أو اضغط رجوع:",    'en': "Re-enter stock symbol or press back:"},
    'retry_analyzer': {'ar': "أعد إدخال رقم الشركة أو اضغط رجوع:",   'en': "Re-enter stock symbol or press back:"},
    'retry_again':    {'ar': "أعد المحاولة أو اضغط رجوع:",            'en': "Try again or press back:"},
    'error_generic':  {'ar': "❌ حدث خطأ:\n`{err}`",                  'en': "❌ An error occurred:\n`{err}`"},
    'error_analysis': {'ar': "❌ حدث خطأ أثناء التحليل:\n`{err}`",    'en': "❌ An error occurred during analysis:\n`{err}`"},
    # ── Follow-up ──
    'qr_followup':  {
        'ar': "هل تريد تحليل سهم آخر أو العودة للقائمة؟",
        'en': "Would you like to analyze another stock or return to the menu?",
    },
    'pdf_followup': {
        'ar': "📊 هل تريد تحليل سهم آخر أو العودة للقائمة الرئيسية؟",
        'en': "📊 Would you like to analyze another stock or return to the main menu?",
    },
    # ── Language ──
    'lang_changed_ar': {'ar': "✅ تم تغيير اللغة إلى العربية.", 'en': "✅ Language changed to Arabic."},
    'lang_changed_en': {'ar': "✅ Language changed to English.", 'en': "✅ Language changed to English."},
    'lang_menu': {
        'ar': "🌐 *اختر اللغة / Choose Language*",
        'en': "🌐 *Choose Language / اختر اللغة*",
    },
    # ── Misc ──
    'unknown_tf':   {'ar': "فاصل زمني غير معروف.",  'en': "Unknown timeframe."},
    'invalid_data': {'ar': "بيانات غير صالحة.",      'en': "Invalid data."},

    # ══════════════════════════════════════════════════════
    # QR ANALYSIS TEXT (returned in _qr_analyze_sync)
    # ══════════════════════════════════════════════════════
    'qr_analysis_title': {
        'ar': "📊 *تحليل القوة الرقمية الثلاثية — {name}*\n",
        'en': "📊 *Triple Digital Power Analysis — {name}*\n",
    },
    'qr_monthly_above':      {'ar': "📅 الفاصل الشهري: إيجابي فوق *{h}*",                                          'en': "📅 Monthly: Positive above *{h}*"},
    'qr_monthly_broke_back': {'ar': "📅 الفاصل الشهري: اخترق *{h}* لكن تراجع — يجب العودة والإغلاق فوقه",         'en': "📅 Monthly: Broke *{h}* but pulled back — needs close above"},
    'qr_monthly_below':      {'ar': "📅 الفاصل الشهري: الإغلاق فوق *{h}*",                                         'en': "📅 Monthly: Needs close above *{h}*"},
    'qr_weekly_above':       {'ar': "📆 الفاصل الأسبوعي: إيجابي فوق *{h}*",                                        'en': "📆 Weekly: Positive above *{h}*"},
    'qr_weekly_broke_back':  {'ar': "📆 الفاصل الأسبوعي: اخترق *{h}* لكن تراجع — يجب العودة والإغلاق فوقه",       'en': "📆 Weekly: Broke *{h}* but pulled back — needs close above"},
    'qr_weekly_below':       {'ar': "📆 الفاصل الأسبوعي: الإغلاق فوق *{h}*",                                       'en': "📆 Weekly: Needs close above *{h}*"},
    'qr_daily_above':        {'ar': "🗓 الفاصل اليومي: إيجابي فوق *{h}*",                                          'en': "🗓 Daily: Positive above *{h}*"},
    'qr_daily_broke_back':   {'ar': "🗓 الفاصل اليومي: اخترق *{h}* لكن تراجع — يجب العودة والإغلاق فوقه",          'en': "🗓 Daily: Broke *{h}* but pulled back — needs close above"},
    'qr_daily_below':        {'ar': "🗓 الفاصل اليومي: الإغلاق فوق *{h}*",                                         'en': "🗓 Daily: Needs close above *{h}*"},
    'qr_disclaimer': {
        'ar': "\n_هذه القراءة على مدرسة القوة الرقمية الثلاثية — ليست دعوة للبيع ولا الشراء_",
        'en': "\n_This reading is based on the Triple Digital Power method — not a buy/sell recommendation_",
    },

    # ══════════════════════════════════════════════════════
    # QR PANEL (image summary panel strings)
    # ══════════════════════════════════════════════════════
    'panel_title': {
        'ar': "بسم الله — تحليل القوة الرقمية الثلاثية لـ {name} ({sym})",
        'en': "Triple Digital Power Analysis — {name} ({sym})",
    },
    'panel_all_above':     {'ar': "السهم إيجابي — أغلق فوق جميع المستويات",             'en': "Stock is positive — closed above all levels"},
    'panel_some_above':    {'ar': "السهم يحاول التعافي — إيجابي على بعض الفواصل",        'en': "Stock attempting recovery — positive on some timeframes"},
    'panel_broke_back':    {'ar': "السهم اخترق بعض المستويات لكنه تراجع — بحاجة لتأكيد",'en': "Stock broke some levels but pulled back — needs confirmation"},
    'panel_all_below':     {'ar': "السهم في مناطق قيعان لكن للآن لم يفتح الموجة",        'en': "Stock in bottom zones but wave not yet opened"},
    'panel_monthly_above': {'ar': "الفاصل الشهري إيجابي فوق {h}",                       'en': "Monthly positive above {h}"},
    'panel_monthly_broke': {'ar': "الفاصل الشهري — اخترق {h} لكن تراجع، يجب العودة والإغلاق فوق {h}", 'en': "Monthly — broke {h} but pulled back, must close above {h}"},
    'panel_monthly_below': {'ar': "الفاصل الشهري — الإغلاق فوق: {h}",                   'en': "Monthly — needs close above: {h}"},
    'panel_weekly_above':  {'ar': "الفاصل الأسبوعي إيجابي فوق {h}",                     'en': "Weekly positive above {h}"},
    'panel_weekly_broke':  {'ar': "الفاصل الأسبوعي — اخترق {h} لكن تراجع، يجب العودة والإغلاق فوق {h}", 'en': "Weekly — broke {h} but pulled back, must close above {h}"},
    'panel_weekly_below':  {'ar': "الفاصل الأسبوعي — الإغلاق فوق: {h}",                 'en': "Weekly — needs close above: {h}"},
    'panel_daily_above':   {'ar': "الفاصل اليومي إيجابي فوق {h}",                       'en': "Daily positive above {h}"},
    'panel_daily_broke':   {'ar': "الفاصل اليومي — اخترق {h} لكن تراجع، يجب العودة والإغلاق فوق {h}",  'en': "Daily — broke {h} but pulled back, must close above {h}"},
    'panel_daily_below':   {'ar': "الفاصل اليومي — الإغلاق فوق: {h}",                   'en': "Daily — needs close above: {h}"},
    # summary sentence parts
    'panel_summary_positive':  {'ar': "الزبدة: السهم إيجابي، {parts}.",                 'en': "Summary: Stock is positive, {parts}."},
    'panel_summary_improving': {'ar': "الزبدة: السهم يتحسن، {parts}.",                  'en': "Summary: Stock is improving, {parts}."},
    'panel_summary_pressure':  {'ar': "الزبدة: السهم لا زال تحت الضغط، {parts}.",       'en': "Summary: Stock still under pressure, {parts}."},
    # daily part
    'panel_part_daily_above':  {'ar': "الفاصل اليومي ايجابي فوق {h}",  'en': "daily positive above {h}"},
    'panel_part_daily_broke':  {'ar': "لبدء ردة الفعل يجب العودة والإغلاق فوق {h}", 'en': "needs to close above {h} to start a reaction"},
    'panel_part_daily_below':  {'ar': "لبدء ردة الفعل يحتاج الإغلاق فوق {h}",       'en': "needs close above {h} to start a reaction"},
    # weekly part
    'panel_part_weekly_above': {'ar': "الفاصل الاسبوعي ايجابي فوق {h}", 'en': "weekly positive above {h}"},
    'panel_part_weekly_broke': {'ar': "للإيجابية يجب العودة والإغلاق فوق {h}", 'en': "must return and close above {h} for positivity"},
    'panel_part_weekly_below': {'ar': "للإيجابية يحتاج العودة فوق {h}",        'en': "needs to return above {h} for positivity"},
    # monthly part
    'panel_part_monthly_above': {'ar': "الفاصل الشهري ايجابي فوق {h}",          'en': "monthly positive above {h}"},
    'panel_part_monthly_broke': {'ar': "لفتح الموجة يجب العودة والإغلاق الشهري فوق {h}", 'en': "must close monthly above {h} to open the wave"},
    'panel_part_monthly_below': {'ar': "لفتح الموجة يحتاج الإغلاق الشهري فوق {h}",      'en': "needs monthly close above {h} to open the wave"},
    'panel_disclaimer': {
        'ar': "القراءة على مدرسة القوة الرقمية الثلاثية — ليست دعوة للبيع والشراء | {date}",
        'en': "Based on Triple Digital Power method — not a buy/sell recommendation | {date}",
    },
    # chart labels
    'qr_chart_title_strict': {'ar': "متشدد", 'en': "Strict"},
    'qr_chart_title_normal': {'ar': "عادي",  'en': "Normal"},
    'qr_chart_abc':          {'ar': " | ABC", 'en': " | ABC"},
    'qr_price_label':        {'ar': "السعر",  'en': "Price"},
    'qr_volume_label':       {'ar': "الحجم",  'en': "Volume"},
    # QR timeframe labels
    'qr_tf_monthly': {'ar': "شهري",   'en': "Monthly"},
    'qr_tf_weekly':  {'ar': "أسبوعي", 'en': "Weekly"},
    'qr_tf_daily':   {'ar': "يومي",   'en': "Daily"},

    # ══════════════════════════════════════════════════════
    # WOLFE CHART LABELS (inside plot_wolfe_chart)
    # ══════════════════════════════════════════════════════
    'wolfe_bullish_label':  {'ar': "ولفي صاعد",  'en': "Bullish Wolfe"},
    'wolfe_bearish_label':  {'ar': "ولفي هابط",  'en': "Bearish Wolfe"},
    'wolfe_close_label':    {'ar': "الإغلاق",    'en': "Close"},
    'wolfe_wave5_label':    {'ar': "الموجة 5",   'en': "Wave 5"},
    'wolfe_target_label':   {'ar': "4 ← 1",      'en': "1 → 4"},
    'wolfe_ratio_label':    {'ar': "النسبة",      'en': "Return"},
    'wolfe_interval_label': {'ar': "الفاصل",      'en': "TF"},

    # ══════════════════════════════════════════════════════
    # SCORE / SIGNALS (compute_score_criteria, gen_signals)
    # ══════════════════════════════════════════════════════
    'score_criteria': {
        'ar': {
            '1':  '1. السعر > متوسط 7',
            '2':  '2. السعر > متوسط 20',
            '3':  '3. السعر > متوسط 50',
            '4':  '4. السعر > متوسط 200',
            '5':  '5. متوسط 50 > متوسط 200',
            '6':  '6. ترتيب المتوسطات إيجابي',
            '7':  '7. خط الماكد > خط الإشارة',
            '8':  '8. الماكد هستوجرام > 0',
            '9':  '9. مؤشر القوة النسبية > 50',
            '10': '10. مؤشر معدل التغير > 0',
            '11': '11. مؤشر ADX > 25',
            '12': '12. مؤشر +DI > مؤشر -DI',
            '13': '13. مؤشر OBV صاعد',
            '14': '14. سيولة شرائية مسيطرة',
            '15': '15. السعر > سحابة الإيشيموكو',
            '16': '16. خط التنكن > خط الكيجن',
            '17': '17. مؤشر SAR إيجابي',
            '18': '18. السعر > مؤشر التمساح',
            '19': '19. السعر > خط منتصف البولينجر',
            '20': '20. السعر > قمة الأسبوع السابق',
        },
        'en': {
            '1':  '1. Price > MA 7',
            '2':  '2. Price > MA 20',
            '3':  '3. Price > MA 50',
            '4':  '4. Price > MA 200',
            '5':  '5. MA 50 > MA 200',
            '6':  '6. MAs in positive order',
            '7':  '7. MACD > Signal Line',
            '8':  '8. MACD Histogram > 0',
            '9':  '9. RSI > 50',
            '10': '10. ROC > 0',
            '11': '11. ADX > 25',
            '12': '12. +DI > -DI',
            '13': '13. OBV Rising',
            '14': '14. Buying volume dominant',
            '15': '15. Price > Ichimoku Cloud',
            '16': '16. Tenkan > Kijun',
            '17': '17. SAR Positive',
            '18': '18. Price > Alligator',
            '19': '19. Price > Bollinger Mid',
            '20': '20. Price > Last Week High',
        },
    },
    'signal_labels': {
        'ar': {
            'sma20':    'السعر مقابل SMA 20',
            'sma50':    'السعر مقابل SMA 50',
            'sma200':   'السعر مقابل SMA 200',
            'ema20':    'السعر مقابل EMA 20',
            'ema50':    'السعر مقابل EMA 50',
            'ema200':   'السعر مقابل EMA 200',
            'sma_cross':'تقاطع SMA 50 / 200',
            'ema_cross':'تقاطع EMA 50 / 200',
            'rsi':      'RSI (14)',
            'macd':     'MACD',
            'roc12':    'ROC 12',
            'adx':      'اتجاه ADX',
            'volume':   'الحجم',
        },
        'en': {
            'sma20':    'Price vs SMA 20',
            'sma50':    'Price vs SMA 50',
            'sma200':   'Price vs SMA 200',
            'ema20':    'Price vs EMA 20',
            'ema50':    'Price vs EMA 50',
            'ema200':   'Price vs EMA 200',
            'sma_cross':'SMA 50 / 200 Cross',
            'ema_cross':'EMA 50 / 200 Cross',
            'rsi':      'RSI (14)',
            'macd':     'MACD',
            'roc12':    'ROC 12',
            'adx':      'ADX Trend',
            'volume':   'Volume',
        },
    },
    'signal_values': {
        'ar': {
            'bullish':         'صاعد ▲',
            'bearish':         'هابط ▼',
            'golden_cross':    'تقاطع ذهبي ▲',
            'death_cross':     'تقاطع سلبي ▼',
            'rsi_overbought':  'تشبع شراء ({v:.1f})',
            'rsi_oversold':    'تشبع بيع ({v:.1f})',
            'rsi_neutral':     'محايد ({v:.1f})',
            'roc_strong_up':   'زخم صاعد قوي ({v:.2f}%)',
            'roc_up':          'زخم صاعد ({v:.2f}%)',
            'roc_down':        'زخم هابط ({v:.2f}%)',
            'roc_strong_down': 'زخم هابط قوي ({v:.2f}%)',
            'adx_strong_up':   'اتجاه صاعد قوي ({v:.0f})',
            'adx_weak_up':     'اتجاه صاعد ضعيف ({v:.0f})',
            'adx_strong_down': 'اتجاه هابط قوي ({v:.0f})',
            'adx_weak_down':   'اتجاه هابط ضعيف ({v:.0f})',
            'vol_high':        'حجم مرتفع ({r:.1f}x)',
            'vol_low':         'حجم منخفض ({r:.1f}x)',
            'vol_normal':      'حجم طبيعي ({r:.1f}x)',
        },
        'en': {
            'bullish':         'Bullish ▲',
            'bearish':         'Bearish ▼',
            'golden_cross':    'Golden Cross ▲',
            'death_cross':     'Death Cross ▼',
            'rsi_overbought':  'Overbought ({v:.1f})',
            'rsi_oversold':    'Oversold ({v:.1f})',
            'rsi_neutral':     'Neutral ({v:.1f})',
            'roc_strong_up':   'Strong Bullish Momentum ({v:.2f}%)',
            'roc_up':          'Bullish Momentum ({v:.2f}%)',
            'roc_down':        'Bearish Momentum ({v:.2f}%)',
            'roc_strong_down': 'Strong Bearish Momentum ({v:.2f}%)',
            'adx_strong_up':   'Strong Uptrend ({v:.0f})',
            'adx_weak_up':     'Weak Uptrend ({v:.0f})',
            'adx_strong_down': 'Strong Downtrend ({v:.0f})',
            'adx_weak_down':   'Weak Downtrend ({v:.0f})',
            'vol_high':        'High Volume ({r:.1f}x)',
            'vol_low':         'Low Volume ({r:.1f}x)',
            'vol_normal':      'Normal Volume ({r:.1f}x)',
        },
    },
    'recommendation': {
        'ar': {
            'strong_positive': 'إيجابي +',
            'positive':        'إيجابي',
            'strong_negative': 'سلبي +',
            'negative':        'سلبي',
            'neutral':         'حياد',
        },
        'en': {
            'strong_positive': 'Strong Positive',
            'positive':        'Positive',
            'strong_negative': 'Strong Negative',
            'negative':        'Negative',
            'neutral':         'Neutral',
        },
    },
    'decision': {
        'ar': {'pos': 'إيجابي', 'neg': 'سلبي', 'neu': 'حياد'},
        'en': {'pos': 'Positive', 'neg': 'Negative', 'neu': 'Neutral'},
    },

    # ══════════════════════════════════════════════════════
    # CANDLE PATTERNS
    # ══════════════════════════════════════════════════════
    'candle_patterns': {
        'ar': {
            'doji':             'دوجي',
            'hammer':           'المطرقة',
            'hanging_man':      'المشنقة',
            'shooting_star':    'النجمة الساقطة',
            'inv_hammer':       'المطرقة المقلوبة',
            'bull_engulf':      'الابتلاع الصعودي',
            'bear_engulf':      'الابتلاع الهبوطي',
            'morning_star':     'نجمة الصباح',
            'evening_star':     'نجمة المساء',
            'three_soldiers':   'ثلاثة جنود بيض',
            'three_crows':      'ثلاثة غربان سوداء',
            'bull_harami':      'هارامي صعودي',
            'bear_harami':      'هارامي هبوطي',
            'tweezer_bottom':   'قاع الملقط',
            'tweezer_top':      'قمة الملقط',
            'dark_cloud':       'الغيمة الداكنة',
            'piercing':         'خط الاختراق',
            'spinning_top':     'القمة الدوارة',
            'marubozu_bull':    'ماروبوزو صعودي',
            'marubozu_bear':    'ماروبوزو هبوطي',
            'bull_kicker':      'كيكر صعودي',
            'bear_kicker':      'كيكر هبوطي',
        },
        'en': {
            'doji':             'Doji',
            'hammer':           'Hammer',
            'hanging_man':      'Hanging Man',
            'shooting_star':    'Shooting Star',
            'inv_hammer':       'Inverted Hammer',
            'bull_engulf':      'Bullish Engulfing',
            'bear_engulf':      'Bearish Engulfing',
            'morning_star':     'Morning Star',
            'evening_star':     'Evening Star',
            'three_soldiers':   'Three White Soldiers',
            'three_crows':      'Three Black Crows',
            'bull_harami':      'Bullish Harami',
            'bear_harami':      'Bearish Harami',
            'tweezer_bottom':   'Tweezer Bottom',
            'tweezer_top':      'Tweezer Top',
            'dark_cloud':       'Dark Cloud Cover',
            'piercing':         'Piercing Line',
            'spinning_top':     'Spinning Top',
            'marubozu_bull':    'Bullish Marubozu',
            'marubozu_bear':    'Bearish Marubozu',
            'bull_kicker':      'Bullish Kicker',
            'bear_kicker':      'Bearish Kicker',
        },
    },

    # ══════════════════════════════════════════════════════
    # PDF REPORT SECTION LABELS
    # ══════════════════════════════════════════════════════
    'pdf': {
        'ar': {
            'title':              'التقرير الفني الشامل',
            'subtitle':           'تحليل فني متكامل للأسواق المالية',
            'generated':          'تاريخ الإنشاء',
            'sector':             'القطاع',
            'industry':           'الصناعة',
            'exchange':           'السوق',
            'currency':           'العملة',
            # price section
            'current_price':      'السعر الحالي',
            'open':               'الافتتاح',
            'high':               'الأعلى',
            'low':                'الأدنى',
            'prev_close':         'الإغلاق السابق',
            'change':             'التغيير',
            'change_pct':         'نسبة التغيير',
            '52w_high':           'أعلى 52 أسبوع',
            '52w_low':            'أدنى 52 أسبوع',
            # fundamental
            'market_cap':         'القيمة السوقية',
            'shares':             'عدد الأسهم',
            'float_shares':       'الأسهم المتداولة',
            'par_value':          'القيمة الاسمية',
            'eps':                'ربح السهم',
            'pe':                 'مكرر الربح',
            'pb':                 'مضاعف القيمة الدفترية',
            'book_value':         'القيمة الدفترية',
            'ps':                 'مضاعف المبيعات',
            'ev_ebitda':          'EV/EBITDA',
            'beta':               'بيتا',
            'dividend':           'توزيع الأرباح',
            'dividend_yield':     'عائد الأرباح',
            'payout_ratio':       'نسبة التوزيع',
            # financial
            'revenue':            'الإيرادات',
            'net_income':         'صافي الربح',
            'ebitda':             'EBITDA',
            'gross_margin':       'هامش الربح الإجمالي',
            'op_margin':          'هامش الربح التشغيلي',
            'net_margin':         'هامش الربح الصافي',
            'roe':                'العائد على حقوق المساهمين',
            'roa':                'العائد على الأصول',
            'current_ratio':      'نسبة التداول',
            'quick_ratio':        'نسبة السيولة السريعة',
            'debt_equity':        'نسبة الدين للحقوق',
            'total_cash':         'إجمالي النقد',
            'total_debt':         'إجمالي الديون',
            # volume
            'volume':             'حجم التداول',
            'avg_volume':         'متوسط الحجم',
            'trading_value':      'قيمة التداول',
            'trades_count':       'عدد الصفقات',
            # performance
            'performance':        'الأداء',
            '1day':               'يوم واحد',
            '1week':              'أسبوع',
            '1month':             'شهر',
            '3months':            '3 أشهر',
            '6months':            '6 أشهر',
            '1year':              'سنة',
            'ytd':                'منذ بداية العام',
            # risk
            'risk':               'مؤشرات المخاطر',
            'daily_vol':          'التذبذب اليومي',
            'annual_vol':         'التذبذب السنوي',
            'sharpe':             'نسبة شارب',
            'sortino':            'نسبة سورتينو',
            'max_dd':             'أقصى تراجع',
            'avg_daily_ret':      'متوسط العائد اليومي',
            'best_day':           'أفضل يوم',
            'worst_day':          'أسوأ يوم',
            # indicators
            'indicators':         'المؤشرات الفنية',
            'signals':            'الإشارات الفنية',
            'score':              'النتيجة',
            'recommendation':     'التوصية',
            # candles
            'candle_patterns':    'نماذج الشموع اليابانية',
            'bullish_pattern':    'صعودي',
            'bearish_pattern':    'هبوطي',
            'neutral_pattern':    'محايد',
            # charts
            'price_chart':        'المخطط السعري',
            'ichimoku_chart':     'مخطط الإيشيموكو',
            'macd_rsi_chart':     'مخطط MACD و RSI',
            'drawdown_chart':     'مخطط التراجع',
            # footer
            'disclaimer':         'هذا التقرير للأغراض المعلوماتية فقط وليس توصية بالشراء أو البيع',
            # score section
            'out_of':             'من أصل',
            'criteria':           'معيار',
        },
        'en': {
            'title':              'Comprehensive Technical Report',
            'subtitle':           'Full Technical Analysis',
            'generated':          'Generated',
            'sector':             'Sector',
            'industry':           'Industry',
            'exchange':           'Exchange',
            'currency':           'Currency',
            'current_price':      'Current Price',
            'open':               'Open',
            'high':               'High',
            'low':                'Low',
            'prev_close':         'Prev Close',
            'change':             'Change',
            'change_pct':         'Change %',
            '52w_high':           '52W High',
            '52w_low':            '52W Low',
            'market_cap':         'Market Cap',
            'shares':             'Shares',
            'float_shares':       'Float Shares',
            'par_value':          'Par Value',
            'eps':                'EPS',
            'pe':                 'P/E Ratio',
            'pb':                 'P/B Ratio',
            'book_value':         'Book Value',
            'ps':                 'P/S Ratio',
            'ev_ebitda':          'EV/EBITDA',
            'beta':               'Beta',
            'dividend':           'Dividend',
            'dividend_yield':     'Dividend Yield',
            'payout_ratio':       'Payout Ratio',
            'revenue':            'Revenue',
            'net_income':         'Net Income',
            'ebitda':             'EBITDA',
            'gross_margin':       'Gross Margin',
            'op_margin':          'Operating Margin',
            'net_margin':         'Net Margin',
            'roe':                'ROE',
            'roa':                'ROA',
            'current_ratio':      'Current Ratio',
            'quick_ratio':        'Quick Ratio',
            'debt_equity':        'Debt/Equity',
            'total_cash':         'Total Cash',
            'total_debt':         'Total Debt',
            'volume':             'Volume',
            'avg_volume':         'Avg Volume',
            'trading_value':      'Trading Value',
            'trades_count':       'Trades Count',
            'performance':        'Performance',
            '1day':               '1 Day',
            '1week':              '1 Week',
            '1month':             '1 Month',
            '3months':            '3 Months',
            '6months':            '6 Months',
            '1year':              '1 Year',
            'ytd':                'YTD',
            'risk':               'Risk Indicators',
            'daily_vol':          'Daily Volatility',
            'annual_vol':         'Annual Volatility',
            'sharpe':             'Sharpe Ratio',
            'sortino':            'Sortino Ratio',
            'max_dd':             'Max Drawdown',
            'avg_daily_ret':      'Avg Daily Return',
            'best_day':           'Best Day',
            'worst_day':          'Worst Day',
            'indicators':         'Technical Indicators',
            'signals':            'Technical Signals',
            'score':              'Score',
            'recommendation':     'Recommendation',
            'candle_patterns':    'Candlestick Patterns',
            'bullish_pattern':    'Bullish',
            'bearish_pattern':    'Bearish',
            'neutral_pattern':    'Neutral',
            'price_chart':        'Price Chart',
            'ichimoku_chart':     'Ichimoku Chart',
            'macd_rsi_chart':     'MACD & RSI Chart',
            'drawdown_chart':     'Drawdown Chart',
            'disclaimer':         'This report is for informational purposes only and is not a buy/sell recommendation',
            'out_of':             'out of',
            'criteria':           'criteria',
        },
    },
}


def t(key: str, lang: str, **kwargs) -> str:
    """Translate key → lang, with optional .format() kwargs."""
    entry = TRANSLATIONS.get(key, {})
    text  = entry.get(lang) or entry.get('ar') or key
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError):
            pass
    return text


def tpdf(key: str, lang: str) -> str:
    """Shortcut for PDF label translations."""
    return TRANSLATIONS['pdf'].get(lang, TRANSLATIONS['pdf']['ar']).get(key, key)


def tsig(key: str, lang: str, **kwargs) -> str:
    """Shortcut for signal value translations."""
    tmpl = TRANSLATIONS['signal_values'].get(lang, TRANSLATIONS['signal_values']['ar']).get(key, key)
    if kwargs:
        try:
            return tmpl.format(**kwargs)
        except (KeyError, ValueError):
            pass
    return tmpl


def tcandle(key: str, lang: str) -> str:
    """Shortcut for candle pattern name translations."""
    return TRANSLATIONS['candle_patterns'].get(lang, TRANSLATIONS['candle_patterns']['ar']).get(key, key)
#################1
# ─────────────────────────────────────────────────────────────
# 1. FONT SETUP
# ─────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))

CAIRO_PATH     = os.path.join(HERE, 'Cairo-Regular.ttf')
AMIRI_REG_PATH = os.path.join(HERE, 'Amiri-Regular.ttf')
AMIRI_BOLD_PATH= os.path.join(HERE, 'Amiri-Bold.ttf')

AR_FONT      = 'Amiri'
AR_FONT_BOLD = 'Amiri-Bold'
AR_RE        = re.compile(r'[\u0600-\u06FF]')
MPL_FONT_PROP      = None
MPL_FONT_PROP_BOLD = None

def _download_font(url, path):
    if not os.path.exists(path):
        try:
            urllib.request.urlretrieve(url, path)
            logger.info(f'Downloaded: {os.path.basename(path)}')
        except Exception as e:
            logger.warning(f'Font download failed ({os.path.basename(path)}): {e}')

def _init_fonts():
    global MPL_FONT_PROP, MPL_FONT_PROP_BOLD, ARABIC_FONT
    _download_font(
        'https://github.com/google/fonts/raw/main/ofl/cairo/static/Cairo-Regular.ttf',
        CAIRO_PATH,
    )
    _download_font(
        'https://github.com/google/fonts/raw/refs/heads/main/ofl/amiri/Amiri-Regular.ttf',
        AMIRI_REG_PATH,
    )
    _download_font(
        'https://github.com/google/fonts/raw/refs/heads/main/ofl/amiri/Amiri-Bold.ttf',
        AMIRI_BOLD_PATH,
    )
    if os.path.exists(AMIRI_REG_PATH):
        try:
            pdfmetrics.registerFont(TTFont(AR_FONT, AMIRI_REG_PATH))
        except Exception:
            pass
    if os.path.exists(AMIRI_BOLD_PATH):
        try:
            pdfmetrics.registerFont(TTFont(AR_FONT_BOLD, AMIRI_BOLD_PATH))
        except Exception:
            pass
    for fp in [AMIRI_REG_PATH, AMIRI_BOLD_PATH, CAIRO_PATH]:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
    if os.path.exists(AMIRI_REG_PATH):
        MPL_FONT_PROP = fm.FontProperties(fname=AMIRI_REG_PATH)
        plt.rcParams['font.family'] = MPL_FONT_PROP.get_name()
    if os.path.exists(AMIRI_BOLD_PATH):
        MPL_FONT_PROP_BOLD = fm.FontProperties(fname=AMIRI_BOLD_PATH)
    plt.rcParams['axes.unicode_minus'] = False
    if os.path.exists(CAIRO_PATH):
        prop = fm.FontProperties(fname=CAIRO_PATH)
        ARABIC_FONT = prop.get_name()
    else:
        ARABIC_FONT = 'DejaVu Sans'
    return ARABIC_FONT

ARABIC_FONT = _init_fonts()
logger.info(f'Fonts initialised. Arabic chart font: {ARABIC_FONT}')
#######################################################################
# ─────────────────────────────────────────────────────────────
# 2. ARABIC TEXT HELPERS
# ─────────────────────────────────────────────────────────────
def ar(text: str) -> str:
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return str(text)

def rtl(txt):
    if txt is None:
        return ''
    s = str(txt)
    if AR_RE.search(s):
        return get_display(arabic_reshaper.reshape(s))
    return s

def tx(txt):
    if txt is None:
        return '-'
    return rtl(str(txt))

def short_text(s, n=40):
    s = str(s or '-')
    return s if len(s) <= n else s[:n - 1] + '…'

def safe(info, key, default=None):
    v = info.get(key)
    return default if v is None else v

# ─────────────────────────────────────────────────────────────
# 3. COMPANY NAMES
# ─────────────────────────────────────────────────────────────
COMPANY_NAMES = {
    '^TASI.SR':'تاسي','1010.SR':'الرياض','1020.SR':'الجزيرة','1030.SR':'الإستثمار',
    '1050.SR':'بي اس اف','1060.SR':'الأول','1080.SR':'العربي','1111.SR':'مجموعة تداول',
    '1120.SR':'الراجحي','1140.SR':'البلاد','1150.SR':'الإنماء','1180.SR':'الأهلي',
    '1182.SR':'أملاك','1183.SR':'سهل','1201.SR':'تكوين','1202.SR':'مبكو',
    '1210.SR':'بي سي آي','1211.SR':'معادن','1212.SR':'أسترا الصناعية','1213.SR':'نسيج',
    '1214.SR':'شاكر','1301.SR':'أسلاك','1302.SR':'بوان','1303.SR':'الصناعات الكهربائية',
    '1304.SR':'اليمامة للحديد','1320.SR':'أنابيب السعودية','1321.SR':'أنابيب الشرق',
    '1322.SR':'أماك','1323.SR':'يو سي آي سي','1810.SR':'سيرا','1820.SR':'بان',
    '1830.SR':'لجام للرياضة','1831.SR':'مهارة','1832.SR':'صدر','1833.SR':'الموارد',
    '1834.SR':'سماسكو','1835.SR':'تمكين','2001.SR':'كيمانول','2010.SR':'سابك',
    '2020.SR':'سابك للمغذيات الزراعية','2030.SR':'المصافي','2040.SR':'الخزف السعودي',
    '2050.SR':'مجموعة صافولا','2060.SR':'التصنيع','2070.SR':'الدوائية','2080.SR':'الغاز',
    '2081.SR':'الخريف','2082.SR':'أكوا','2083.SR':'مرافق','2084.SR':'مياهنا',
    '2090.SR':'جبسكو','2100.SR':'وفرة','2110.SR':'الكابلات السعودية','2120.SR':'متطورة',
    '2130.SR':'صدق','2140.SR':'أيان','2150.SR':'زجاج','2160.SR':'أميانتيت',
    '2170.SR':'اللجين','2180.SR':'فيبكو','2190.SR':'سيسكو القابضة','2200.SR':'أنابيب',
    '2210.SR':'نماء للكيماويات','2220.SR':'معدنية','2222.SR':'أرامكو السعودية',
    '2223.SR':'لوبريف','2230.SR':'الكيميائية','2240.SR':'صناعات','2250.SR':'المجموعة السعودية',
    '2270.SR':'سدافكو','2280.SR':'المراعي','2281.SR':'تنمية','2282.SR':'نقي',
    '2283.SR':'المطاحن الأولى','2284.SR':'المطاحن الحديثة','2285.SR':'المطاحن العربية',
    '2286.SR':'المطاحن الرابعة','2287.SR':'إنتاج','2288.SR':'نفوذ','2290.SR':'ينساب',
    '2300.SR':'صناعة الورق','2310.SR':'سبكيم العالمية','2320.SR':'البابطين',
    '2330.SR':'المتقدمة','2340.SR':'ارتيكس','2350.SR':'كيان السعودية','2360.SR':'الفخارية',
    '2370.SR':'مسك','2380.SR':'بترو رابغ','2381.SR':'الحفر العربية','2382.SR':'أديس',
    '3002.SR':'أسمنت نجران','3003.SR':'أسمنت المدينة','3004.SR':'أسمنت الشمالية',
    '3005.SR':'أسمنت ام القرى','3007.SR':'الواحة','3008.SR':'الكثيري',
    '3010.SR':'أسمنت العربية','3020.SR':'أسمنت اليمامة','3030.SR':'أسمنت السعودية',
    '3040.SR':'أسمنت القصيم','3050.SR':'أسمنت الجنوب','3060.SR':'أسمنت ينبع',
    '3080.SR':'أسمنت الشرقية','3090.SR':'أسمنت تبوك','3091.SR':'أسمنت الجوف',
    '3092.SR':'أسمنت الرياض','4001.SR':'أسواق ع العثيم','4002.SR':'المواساة',
    '4003.SR':'إكسترا','4004.SR':'دله الصحية','4005.SR':'رعاية','4006.SR':'أسواق المزرعة',
    '4007.SR':'الحمادي','4008.SR':'ساكو','4009.SR':'السعودي الألماني','4011.SR':'لازوردي',
    '4012.SR':'الأصيل','4013.SR':'سليمان الحبيب','4014.SR':'دار المعدات',
    '4015.SR':'جمجوم فارما','4016.SR':'أفالون فارما','4017.SR':'فقيه الطبية',
    '4018.SR':'الموسى','4019.SR':'اس ام سي','4020.SR':'العقارية',
    '4021.SR':'المركز الكندي الطبي','4030.SR':'البحري','4031.SR':'الخدمات الأرضية',
    '4040.SR':'سابتكو','4050.SR':'ساسكو','4051.SR':'باعظيم','4061.SR':'أنعام القابضة',
    '4070.SR':'تهامة','4071.SR':'العربية','4072.SR':'إم بي سي','4080.SR':'سناد القابضة',
    '4081.SR':'النايفات','4082.SR':'مرنة','4083.SR':'تسهيل','4084.SR':'دراية',
    '4090.SR':'طيبة','4100.SR':'مكة','4110.SR':'باتك','4130.SR':'درب السعودية',
    '4140.SR':'صادرات','4141.SR':'العمران','4142.SR':'كابلات الرياض','4143.SR':'تالكو',
    '4144.SR':'رؤوم','4145.SR':'أو جي سي','4146.SR':'جاز','4147.SR':'سي جي إس',
    '4148.SR':'الوسائل الصناعية','4150.SR':'التعمير','4160.SR':'ثمار','4161.SR':'بن داود',
    '4162.SR':'المنجم','4163.SR':'الدواء','4164.SR':'النهدي','4165.SR':'الماجد للعود',
    '4170.SR':'شمس','4180.SR':'مجموعة فتيحي','4190.SR':'جرير','4191.SR':'أبو معطي',
    '4192.SR':'السيف غاليري','4193.SR':'نايس ون','4194.SR':'محطة البناء','4200.SR':'الدريس',
    '4210.SR':'الأبحاث والإعلام','4220.SR':'إعمار','4230.SR':'البحر الأحمر',
    '4240.SR':'سينومي ريتيل','4250.SR':'جبل عمر','4260.SR':'بدجت السعودية',
    '4261.SR':'ذيب','4262.SR':'لومي','4263.SR':'سال','4264.SR':'طيران ناس',
    '4265.SR':'شري','4270.SR':'طباعة وتغليف','4280.SR':'المملكة','4290.SR':'الخليج للتدريب',
    '4291.SR':'الوطنية للتعليم','4292.SR':'عطاء','4300.SR':'دار الأركان',
    '4310.SR':'مدينة المعرفة','4320.SR':'الأندلس','4321.SR':'سينومي سنترز','4322.SR':'رتال',
    '4323.SR':'سمو','4324.SR':'بنان','4325.SR':'مسار','4326.SR':'الماجدية',
    '4327.SR':'الرمز','4330.SR':'الرياض ريت','4331.SR':'الجزيرة ريت',
    '4332.SR':'جدوى ريت الحرمين','4333.SR':'تعليم ريت','4334.SR':'المعذر ريت',
    '4335.SR':'مشاركة ريت','4336.SR':'ملكية ريت','4337.SR':'العزيزية ريت',
    '4338.SR':'الأهلي ريت 1','4339.SR':'دراية ريت','4340.SR':'الراجحي ريت',
    '4342.SR':'جدوى ريت السعودية','4344.SR':'سدكو كابيتال ريت',
    '4345.SR':'الإنماء ريت للتجزئة','4346.SR':'ميفك ريت','4347.SR':'بنيان ريت',
    '4348.SR':'الخبير ريت','4349.SR':'الإنماء ريت الفندقي','4350.SR':'الإستثمار ريت',
    '5110.SR':'كهرباء السعودية','6001.SR':'حلواني إخوان','6002.SR':'هرفي للأغذية',
    '6004.SR':'كاتريون','6010.SR':'نادك','6012.SR':'ريدان','6013.SR':'التطويرية الغذائية',
    '6014.SR':'الآمار','6015.SR':'أمريكانا','6016.SR':'برغرايززر','6017.SR':'جاهز',
    '6018.SR':'الأندية للرياضة','6019.SR':'المسار الشامل','6020.SR':'جاكو',
    '6040.SR':'تبوك الزراعية','6050.SR':'الأسماك','6060.SR':'الشرقية للتنمية',
    '6070.SR':'الجوف','6090.SR':'جازادكو','7010.SR':'اس تي سي','7020.SR':'إتحاد إتصالات',
    '7030.SR':'زين السعودية','7040.SR':'قو للإتصالات','7200.SR':'ام آي اس',
    '7201.SR':'بحر العرب','7202.SR':'سلوشنز','7203.SR':'علم','7204.SR':'توبي',
    '7211.SR':'عزم','8010.SR':'التعاونية','8012.SR':'جزيرة تكافل','8020.SR':'ملاذ للتأمين',
    '8030.SR':'ميدغلف للتأمين','8040.SR':'متكاملة','8050.SR':'سلامة','8060.SR':'ولاء',
    '8070.SR':'الدرع العربي','8100.SR':'سايكو','8120.SR':'إتحاد الخليج الأهلية',
    '8150.SR':'أسيج','8160.SR':'التأمين العربية','8170.SR':'الاتحاد',
    '8180.SR':'الصقر للتأمين','8190.SR':'المتحدة للتأمين','8200.SR':'الإعادة السعودية',
    '8210.SR':'بوبا العربية','8230.SR':'تكافل الراجحي','8240.SR':'تْشب',
    '8250.SR':'جي آي جي','8260.SR':'الخليجية العامة','8270.SR':'ليفا','8280.SR':'ليفا',
    '8300.SR':'الوطنية','8310.SR':'أمانة للتأمين','8311.SR':'عناية','8313.SR':'رسن',
}

TICKER_ALIASES = {
    "TASI": "^TASI.SR",
    "^TASI": "^TASI.SR",
    "^TASI.SR": "^TASI.SR",
    "تاسي": "^TASI.SR",
    "تاسى": "^TASI.SR",
}

def _normalize_arabic(text: str) -> str:
    text = text.strip()
    text = text.replace("ى", "ي").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    return text

def _normalize_key(text: str) -> str:
    return _normalize_arabic(text.upper())

def get_name(ticker: str) -> str:
    return COMPANY_NAMES.get(ticker, ticker)

_ALIAS_MAP = {
    _normalize_key(alias): canonical
    for alias, canonical in TICKER_ALIASES.items()
}

def find_ticker(query: str) -> str | None:
    query = query.strip()
    query_key = _normalize_key(query)
    query_normalized = _normalize_arabic(query)
    if query_key in _ALIAS_MAP:
        return _ALIAS_MAP[query_key]
    for ticker, name in COMPANY_NAMES.items():
        ticker_upper = ticker.upper()
        if query_key == ticker_upper:
            return ticker
        code = ticker_upper[:-3] if ticker_upper.endswith(".SR") else ticker_upper
        if query_key == code:
            return ticker
        code_clean = code.lstrip("^")
        if query_key == code_clean:
            return ticker
        if query_normalized == _normalize_arabic(name):
            return ticker
    if len(query_normalized) >= 2:
        for ticker, name in COMPANY_NAMES.items():
            if query_normalized in _normalize_arabic(name):
                return ticker
    return None

# ─────────────────────────────────────────────────────────────
# 3a. SECTOR MAP
# ─────────────────────────────────────────────────────────────
SECTOR_MAP = {
    '1010.SR':('المالية','البنوك'),'1020.SR':('المالية','البنوك'),'1030.SR':('المالية','البنوك'),
    '1050.SR':('المالية','البنوك'),'1060.SR':('المالية','البنوك'),'1080.SR':('المالية','البنوك'),
    '1120.SR':('المالية','البنوك'),'1140.SR':('المالية','البنوك'),'1150.SR':('المالية','البنوك'),
    '1180.SR':('المالية','البنوك'),'1182.SR':('المالية','البنوك'),'1183.SR':('المالية','البنوك'),
    '8010.SR':('المالية','التأمين'),'8012.SR':('المالية','التأمين'),'8020.SR':('المالية','التأمين'),
    '8030.SR':('المالية','التأمين'),'8040.SR':('المالية','التأمين'),'8050.SR':('المالية','التأمين'),
    '8060.SR':('المالية','التأمين'),'8070.SR':('المالية','التأمين'),'8100.SR':('المالية','التأمين'),
    '8120.SR':('المالية','التأمين'),'8150.SR':('المالية','التأمين'),'8160.SR':('المالية','التأمين'),
    '8170.SR':('المالية','التأمين'),'8180.SR':('المالية','التأمين'),'8190.SR':('المالية','التأمين'),
    '8200.SR':('المالية','التأمين'),'8210.SR':('المالية','التأمين'),'8230.SR':('المالية','التأمين'),
    '8240.SR':('المالية','التأمين'),'8250.SR':('المالية','التأمين'),'8260.SR':('المالية','التأمين'),
    '8270.SR':('المالية','التأمين'),'8280.SR':('المالية','التأمين'),'8300.SR':('المالية','التأمين'),
    '8310.SR':('المالية','التأمين'),'8311.SR':('المالية','التأمين'),'8313.SR':('المالية','التأمين'),
    '2001.SR':('المواد الأساسية','البتروكيماويات'),'2010.SR':('المواد الأساسية','البتروكيماويات'),
    '2020.SR':('المواد الأساسية','البتروكيماويات'),'2060.SR':('المواد الأساسية','البتروكيماويات'),
    '2080.SR':('المواد الأساسية','البتروكيماويات'),'2090.SR':('المواد الأساسية','البتروكيماويات'),
    '2110.SR':('المواد الأساسية','البتروكيماويات'),'2120.SR':('المواد الأساسية','البتروكيماويات'),
    '2130.SR':('المواد الأساسية','البتروكيماويات'),'2140.SR':('المواد الأساسية','البتروكيماويات'),
    '2150.SR':('المواد الأساسية','البتروكيماويات'),'2160.SR':('المواد الأساسية','البتروكيماويات'),
    '2170.SR':('المواد الأساسية','البتروكيماويات'),'2180.SR':('المواد الأساسية','البتروكيماويات'),
    '2190.SR':('المواد الأساسية','البتروكيماويات'),'2200.SR':('المواد الأساسية','البتروكيماويات'),
    '2210.SR':('المواد الأساسية','البتروكيماويات'),'2220.SR':('المواد الأساسية','البتروكيماويات'),
    '2230.SR':('المواد الأساسية','البتروكيماويات'),'2240.SR':('المواد الأساسية','البتروكيماويات'),
    '2250.SR':('المواد الأساسية','البتروكيماويات'),'2270.SR':('المواد الأساسية','البتروكيماويات'),
    '2290.SR':('المواد الأساسية','البتروكيماويات'),'2300.SR':('المواد الأساسية','البتروكيماويات'),
    '2310.SR':('المواد الأساسية','البتروكيماويات'),'2320.SR':('المواد الأساسية','البتروكيماويات'),
    '2330.SR':('المواد الأساسية','البتروكيماويات'),'2340.SR':('المواد الأساسية','البتروكيماويات'),
    '2350.SR':('المواد الأساسية','البتروكيماويات'),'2360.SR':('المواد الأساسية','البتروكيماويات'),
    '2370.SR':('المواد الأساسية','البتروكيماويات'),'2380.SR':('المواد الأساسية','البتروكيماويات'),
    '2222.SR':('الطاقة','النفط والغاز'),'2030.SR':('الطاقة','النفط والغاز'),
    '2381.SR':('الطاقة','النفط والغاز'),'2382.SR':('الطاقة','النفط والغاز'),
    '3002.SR':('المواد الأساسية','الإسمنت'),'3003.SR':('المواد الأساسية','الإسمنت'),
    '3004.SR':('المواد الأساسية','الإسمنت'),'3005.SR':('المواد الأساسية','الإسمنت'),
    '3007.SR':('المواد الأساسية','الإسمنت'),'3008.SR':('المواد الأساسية','الإسمنت'),
    '3010.SR':('المواد الأساسية','الإسمنت'),'3020.SR':('المواد الأساسية','الإسمنت'),
    '3030.SR':('المواد الأساسية','الإسمنت'),'3040.SR':('المواد الأساسية','الإسمنت'),
    '3050.SR':('المواد الأساسية','الإسمنت'),'3060.SR':('المواد الأساسية','الإسمنت'),
    '3080.SR':('المواد الأساسية','الإسمنت'),'3090.SR':('المواد الأساسية','الإسمنت'),
    '3091.SR':('المواد الأساسية','الإسمنت'),'3092.SR':('المواد الأساسية','الإسمنت'),
    '4001.SR':('السلع الاستهلاكية','تجارة التجزئة'),'4003.SR':('السلع الاستهلاكية','تجارة التجزئة'),
    '4006.SR':('السلع الاستهلاكية','تجارة التجزئة'),'4011.SR':('السلع الاستهلاكية','تجارة التجزئة'),
    '4190.SR':('السلع الاستهلاكية','تجارة التجزئة'),'4192.SR':('السلع الاستهلاكية','تجارة التجزئة'),
    '4193.SR':('السلع الاستهلاكية','تجارة التجزئة'),'4240.SR':('السلع الاستهلاكية','تجارة التجزئة'),
    '4002.SR':('الرعاية الصحية','الخدمات الصحية'),'4004.SR':('الرعاية الصحية','الخدمات الصحية'),
    '4005.SR':('الرعاية الصحية','الخدمات الصحية'),'4007.SR':('الرعاية الصحية','الخدمات الصحية'),
    '4009.SR':('الرعاية الصحية','الخدمات الصحية'),'4012.SR':('الرعاية الصحية','الخدمات الصحية'),
    '4013.SR':('الرعاية الصحية','الخدمات الصحية'),'4014.SR':('الرعاية الصحية','الخدمات الصحية'),
    '4015.SR':('الرعاية الصحية','الصيدلانيات'),'4016.SR':('الرعاية الصحية','الصيدلانيات'),
    '4017.SR':('الرعاية الصحية','الخدمات الصحية'),'4018.SR':('الرعاية الصحية','الخدمات الصحية'),
    '4019.SR':('الرعاية الصحية','الخدمات الصحية'),'4021.SR':('الرعاية الصحية','الخدمات الصحية'),
    '7010.SR':('الاتصالات','خدمات الاتصالات'),'7020.SR':('الاتصالات','خدمات الاتصالات'),
    '7030.SR':('الاتصالات','خدمات الاتصالات'),'7040.SR':('الاتصالات','خدمات الاتصالات'),
    '7200.SR':('الاتصالات','تقنية المعلومات'),'7201.SR':('الاتصالات','تقنية المعلومات'),
    '7202.SR':('الاتصالات','تقنية المعلومات'),'7203.SR':('الاتصالات','تقنية المعلومات'),
    '7204.SR':('الاتصالات','تقنية المعلومات'),'7211.SR':('الاتصالات','خدمات الاتصالات'),
    '2040.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'2050.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '2280.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'2281.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '2282.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'2283.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '2284.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'2285.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '2286.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'2287.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '2288.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6001.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '6002.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6004.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '6010.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6012.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '6013.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6014.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '6015.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6016.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),
    '6017.SR':('السلع الاستهلاكية','الأغذية والمشروبات'),'6040.SR':('السلع الاستهلاكية','الزراعة والأغذية'),
    '6050.SR':('السلع الاستهلاكية','الزراعة والأغذية'),'6060.SR':('السلع الاستهلاكية','الزراعة والأغذية'),
    '6070.SR':('السلع الاستهلاكية','الزراعة والأغذية'),'6090.SR':('السلع الاستهلاكية','الزراعة والأغذية'),
    '4020.SR':('العقارات','التطوير العقاري'),'4220.SR':('العقارات','التطوير العقاري'),
    '4230.SR':('العقارات','التطوير العقاري'),'4250.SR':('العقارات','التطوير العقاري'),
    '4300.SR':('العقارات','التطوير العقاري'),'4310.SR':('العقارات','التطوير العقاري'),
    '4320.SR':('العقارات','التطوير العقاري'),'4321.SR':('العقارات','مراكز التسوق'),
    '4322.SR':('العقارات','التطوير العقاري'),'4323.SR':('العقارات','التطوير العقاري'),
    '4324.SR':('العقارات','التطوير العقاري'),'4325.SR':('العقارات','التطوير العقاري'),
    '4330.SR':('العقارات','صناديق الاستثمار العقاري'),'4331.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4332.SR':('العقارات','صناديق الاستثمار العقاري'),'4333.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4334.SR':('العقارات','صناديق الاستثمار العقاري'),'4335.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4336.SR':('العقارات','صناديق الاستثمار العقاري'),'4337.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4338.SR':('العقارات','صناديق الاستثمار العقاري'),'4339.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4340.SR':('العقارات','صناديق الاستثمار العقاري'),'4342.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4344.SR':('العقارات','صناديق الاستثمار العقاري'),'4345.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4346.SR':('العقارات','صناديق الاستثمار العقاري'),'4347.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4348.SR':('العقارات','صناديق الاستثمار العقاري'),'4349.SR':('العقارات','صناديق الاستثمار العقاري'),
    '4350.SR':('العقارات','صناديق الاستثمار العقاري'),
    '5110.SR':('المرافق العامة','الكهرباء والمياه'),'2082.SR':('المرافق العامة','الكهرباء والمياه'),
    '2083.SR':('المرافق العامة','الكهرباء والمياه'),'2084.SR':('المرافق العامة','الكهرباء والمياه'),
    '1201.SR':('الصناعة','الصناعات التحويلية'),'1202.SR':('الصناعة','الصناعات التحويلية'),
    '1210.SR':('الصناعة','التعدين والمعادن'),'1211.SR':('الصناعة','التعدين والمعادن'),
    '1212.SR':('الصناعة','الصناعات التحويلية'),'1213.SR':('الصناعة','الصناعات التحويلية'),
    '1214.SR':('الصناعة','الصناعات التحويلية'),'1301.SR':('الصناعة','الصناعات التحويلية'),
    '1302.SR':('الصناعة','الصناعات التحويلية'),'1303.SR':('الصناعة','الصناعات التحويلية'),
    '1304.SR':('الصناعة','الصناعات التحويلية'),'1320.SR':('الصناعة','الصناعات التحويلية'),
    '1321.SR':('الصناعة','الصناعات التحويلية'),'1322.SR':('الصناعة','الصناعات التحويلية'),
    '1323.SR':('الصناعة','الصناعات التحويلية'),
    '4030.SR':('الصناعة','النقل البحري'),'4031.SR':('الصناعة','الخدمات الأرضية'),
    '4040.SR':('الصناعة','النقل البري'),'4050.SR':('الصناعة','محطات الوقود'),
    '4080.SR':('الصناعة','الخدمات اللوجستية'),'4260.SR':('الصناعة','تأجير السيارات'),
    '4261.SR':('الصناعة','تأجير السيارات'),'4263.SR':('الصناعة','الخدمات اللوجستية'),
    '4264.SR':('الصناعة','النقل الجوي'),
    '4070.SR':('الخدمات','الإعلام والترفيه'),'4071.SR':('الخدمات','الإعلام والترفيه'),
    '4072.SR':('الخدمات','الإعلام والترفيه'),
    '4290.SR':('الخدمات','التعليم'),'4291.SR':('الخدمات','التعليم'),'4292.SR':('الخدمات','التعليم'),
    '1111.SR':('المالية','أسواق المال'),
}

def get_sector_industry(ticker):
    return SECTOR_MAP.get(ticker, (None, None))

# ─────────────────────────────────────────────────────────────
# 3b. STOCKS SCRAPER INTEGRATION
# ─────────────────────────────────────────────────────────────
# 3b. STOCKS STATIC DATA INTEGRATION
# Priority: STOCKS data overrides yfinance for fundamental fields.
# Falls back to yfinance if STOCKS data is unavailable or empty.
# ─────────────────────────────────────────────────────────────

# ── Static fundamental data (sourced from STOCKS) ──────────────
# Key = Tadawul ticker (without .SR)
# Fields: Numberofshare (million), Eps, Bookvalue, Parallel_value, PE_ratio, PB_ratio
STOCKS_STATIC_DATA = {
        "1010": {"Numberofshare": "4,000.00", "Eps": "2.60", "Bookvalue": "16.03", "Parallel_value": "10.00", "PE_ratio": "8.3", "PB_ratio": "1.35", "ROA": "", "ROE": "16.91"},
    "1020": {"Numberofshare": "1,281.25", "Eps": "1.17", "Bookvalue": "11.73", "Parallel_value": "10.00", "PE_ratio": "9.99", "PB_ratio": "1", "ROA": "", "ROE": "10.54"},
    "1030": {"Numberofshare": "1,250.00", "Eps": "1.95", "Bookvalue": "13.70", "Parallel_value": "10.00", "PE_ratio": "8.86", "PB_ratio": "0.98", "ROA": "", "ROE": "14.76"},
    "1050": {"Numberofshare": "2,500.00", "Eps": "2.14", "Bookvalue": "17.09", "Parallel_value": "10.00", "PE_ratio": "9.4", "PB_ratio": "1.18", "ROA": "", "ROE": "13.08"},
    "1060": {"Numberofshare": "2,054.80", "Eps": "4.11", "Bookvalue": "32.58", "Parallel_value": "10.00", "PE_ratio": "8.87", "PB_ratio": "1.14", "ROA": "", "ROE": "13.16"},
    "1080": {"Numberofshare": "2,000.00", "Eps": "2.56", "Bookvalue": "20.86", "Parallel_value": "10.00", "PE_ratio": "8.71", "PB_ratio": "1.05", "ROA": "", "ROE": "12.73"},
    "1111": {"Numberofshare": "120.00", "Eps": "3.30", "Bookvalue": "28.69", "Parallel_value": "10.00", "PE_ratio": "42.71", "PB_ratio": "4.91", "ROA": "4.45", "ROE": "11.41"},
    "1120": {"Numberofshare": "4,000.00", "Eps": "6.20", "Bookvalue": "28.71", "Parallel_value": "10.00", "PE_ratio": "17.41", "PB_ratio": "3.76", "ROA": "", "ROE": "23.13"},
    "1140": {"Numberofshare": "1,500.00", "Eps": "2.03", "Bookvalue": "12.61", "Parallel_value": "10.00", "PE_ratio": "13.12", "PB_ratio": "2.12", "ROA": "", "ROE": "17.13"},
    "1150": {"Numberofshare": "2,500.00", "Eps": "2.56", "Bookvalue": "14.30", "Parallel_value": "10.00", "PE_ratio": "11.57", "PB_ratio": "2.07", "ROA": "", "ROE": "18.7"},
    "1180": {"Numberofshare": "6,000.00", "Eps": "4.17", "Bookvalue": "30.94", "Parallel_value": "10.00", "PE_ratio": "10.3", "PB_ratio": "1.39", "ROA": "", "ROE": "14.01"},
    "1182": {"Numberofshare": "101.93", "Eps": "0.64", "Bookvalue": "12.57", "Parallel_value": "10.00", "PE_ratio": "15.53", "PB_ratio": "0.8", "ROA": "", "ROE": "5.21"},
    "1183": {"Numberofshare": "100.00", "Eps": "0.51", "Bookvalue": "17.38", "Parallel_value": "10.00", "PE_ratio": "29.73", "PB_ratio": "0.82", "ROA": "", "ROE": "2.96"},
    "1201": {"Numberofshare": "76.46", "Eps": "(1.33 )", "Bookvalue": "4.46", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.22", "ROA": "-7.92", "ROE": "-25.89"},
    "1202": {"Numberofshare": "86.67", "Eps": "0.27", "Bookvalue": "18.79", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "0.92", "ROA": "0.9", "ROE": "1.45"},
    "1210": {"Numberofshare": "27.50", "Eps": "0.63", "Bookvalue": "21.46", "Parallel_value": "10.00", "PE_ratio": "39.66", "PB_ratio": "1.17", "ROA": "1.42", "ROE": "2.92"},
    "1211": {"Numberofshare": "3,888.76", "Eps": "1.91", "Bookvalue": "15.84", "Parallel_value": "10.00", "PE_ratio": "37.04", "PB_ratio": "4.43", "ROA": "6.26", "ROE": "12.95"},
    "1212": {"Numberofshare": "80.00", "Eps": "8.34", "Bookvalue": "37.02", "Parallel_value": "10.00", "PE_ratio": "18", "PB_ratio": "3.89", "ROA": "15.24", "ROE": "24.31"},
    "1213": {"Numberofshare": "10.90", "Eps": "(3.12 )", "Bookvalue": "1.38", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "17.21", "ROA": "-12.46", "ROE": "-108.08"},
    "1214": {"Numberofshare": "67.71", "Eps": "1.23", "Bookvalue": "12.79", "Parallel_value": "10.00", "PE_ratio": "13.29", "PB_ratio": "1.27", "ROA": "4.8", "ROE": "9.91"},
    "1301": {"Numberofshare": "28.08", "Eps": "0.18", "Bookvalue": "12.67", "Parallel_value": "10.00", "PE_ratio": "98.06", "PB_ratio": "1.39", "ROA": "1.06", "ROE": "1.4"},
    "1302": {"Numberofshare": "60.00", "Eps": "3.64", "Bookvalue": "18.17", "Parallel_value": "10.00", "PE_ratio": "12.56", "PB_ratio": "2.46", "ROA": "7.07", "ROE": "21.63"},
    "1303": {"Numberofshare": "1,125.00", "Eps": "", "Bookvalue": "1.15", "Parallel_value": "", "PE_ratio": "31.07", "PB_ratio": "15.03", "ROA": "27.71", "ROE": "56.14"},
    "1304": {"Numberofshare": "50.80", "Eps": "1.82", "Bookvalue": "12.98", "Parallel_value": "10.00", "PE_ratio": "22.63", "PB_ratio": "2.93", "ROA": "4.81", "ROE": "14.8"},
    "1320": {"Numberofshare": "51.00", "Eps": "3.76", "Bookvalue": "16.72", "Parallel_value": "10.00", "PE_ratio": "18.08", "PB_ratio": "2.92", "ROA": "10.23", "ROE": "22.33"},
    "1321": {"Numberofshare": "31.50", "Eps": "15.70", "Bookvalue": "44.45", "Parallel_value": "10.00", "PE_ratio": "11.21", "PB_ratio": "3.96", "ROA": "28.67", "ROE": "40.37"},
    "1322": {"Numberofshare": "90.00", "Eps": "3.12", "Bookvalue": "14.73", "Parallel_value": "10.00", "PE_ratio": "30.08", "PB_ratio": "6.07", "ROA": "18.71", "ROE": "21.77"},
    "1323": {"Numberofshare": "40.00", "Eps": "1.98", "Bookvalue": "14.71", "Parallel_value": "10.00", "PE_ratio": "15.21", "PB_ratio": "1.64", "ROA": "7.62", "ROE": "13.96"},
    "1810": {"Numberofshare": "300.00", "Eps": "0.15", "Bookvalue": "19.20", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.2", "ROA": "0.42", "ROE": "0.8"},
    "1820": {"Numberofshare": "315.00", "Eps": "(0.64 )", "Bookvalue": "0.01", "Parallel_value": "1.00", "PE_ratio": "سالب", "PB_ratio": "199.84", "ROA": "-10.67", "ROE": "-192.79"},
    "1830": {"Numberofshare": "52.38", "Eps": "5.82", "Bookvalue": "22.91", "Parallel_value": "10.00", "PE_ratio": "15.49", "PB_ratio": "3.87", "ROA": "7.89", "ROE": "25.06"},
    "1831": {"Numberofshare": "475.00", "Eps": "0.57", "Bookvalue": "1.84", "Parallel_value": "1.00", "PE_ratio": "16.64", "PB_ratio": "3.1", "ROA": "14.08", "ROE": "35.19"},
    "1832": {"Numberofshare": "175.00", "Eps": "(0.02 )", "Bookvalue": "0.94", "Parallel_value": "1.00", "PE_ratio": "سالب", "PB_ratio": "2.84", "ROA": "-1.23", "ROE": "-2.04"},
    "1833": {"Numberofshare": "20.00", "Eps": "6.92", "Bookvalue": "25.30", "Parallel_value": "10.00", "PE_ratio": "11.81", "PB_ratio": "3.36", "ROA": "14.02", "ROE": "30.63"},
    "1834": {"Numberofshare": "400.00", "Eps": "0.38", "Bookvalue": "1.60", "Parallel_value": "1.00", "PE_ratio": "14.08", "PB_ratio": "3.45", "ROA": "13", "ROE": "24.31"},
    "1835": {"Numberofshare": "26.50", "Eps": "3.59", "Bookvalue": "13.27", "Parallel_value": "10.00", "PE_ratio": "12.73", "PB_ratio": "3.34", "ROA": "16.54", "ROE": "27.12"},
    "2001": {"Numberofshare": "67.45", "Eps": "(10.46 )", "Bookvalue": "3.83", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.23", "ROA": "-41.74", "ROE": "-115.44"},
    "2010": {"Numberofshare": "3,000.00", "Eps": "(8.59 )", "Bookvalue": "42.91", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.4", "ROA": "-9.88", "ROE": "-18.09"},
    "2020": {"Numberofshare": "476.04", "Eps": "9.08", "Bookvalue": "44.54", "Parallel_value": "10.00", "PE_ratio": "16.69", "PB_ratio": "3.4", "ROA": "16.46", "ROE": "21.79"},
    "2030": {"Numberofshare": "15.00", "Eps": "(4.01 )", "Bookvalue": "18.89", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.4", "ROA": "-18.09", "ROE": "-19.2"},
    "2040": {"Numberofshare": "100.00", "Eps": "1.81", "Bookvalue": "15.54", "Parallel_value": "10.00", "PE_ratio": "51.41", "PB_ratio": "1.84", "ROA": "6.58", "ROE": "12.14"},
    "2050": {"Numberofshare": "300.00", "Eps": "2.91", "Bookvalue": "18.39", "Parallel_value": "10.00", "PE_ratio": "13.93", "PB_ratio": "1.44", "ROA": "4.18", "ROE": "17.25"},
    "2060": {"Numberofshare": "668.91", "Eps": "(2.64 )", "Bookvalue": "11.70", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.85", "ROA": "-7.52", "ROE": "-20.35"},
    "2070": {"Numberofshare": "120.00", "Eps": "1.54", "Bookvalue": "13.31", "Parallel_value": "10.00", "PE_ratio": "23.33", "PB_ratio": "2.24", "ROA": "4.24", "ROE": "12.39"},
    "2080": {"Numberofshare": "75.00", "Eps": "3.32", "Bookvalue": "26.24", "Parallel_value": "10.00", "PE_ratio": "27.11", "PB_ratio": "3.35", "ROA": "9.08", "ROE": "12.86"},
    "2081": {"Numberofshare": "35.00", "Eps": "7.31", "Bookvalue": "26.16", "Parallel_value": "10.00", "PE_ratio": "16.13", "PB_ratio": "4.4", "ROA": "9.38", "ROE": "30.23"},
    "2082": {"Numberofshare": "766.49", "Eps": "2.42", "Bookvalue": "37.87", "Parallel_value": "10.00", "PE_ratio": "82.1", "PB_ratio": "4.48", "ROA": "2.92", "ROE": "7.28"},
    "2083": {"Numberofshare": "250.00", "Eps": "1.80", "Bookvalue": "22.44", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.4", "ROA": "1.99", "ROE": "8.3"},
    "2084": {"Numberofshare": "160.93", "Eps": "0.45", "Bookvalue": "2.95", "Parallel_value": "1.00", "PE_ratio": "38.89", "PB_ratio": "5.93", "ROA": "5.11", "ROE": "15.79"},
    "2090": {"Numberofshare": "31.67", "Eps": "(0.97 )", "Bookvalue": "9.84", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.48", "ROA": "-7.9", "ROE": "-9.35"},
    "2100": {"Numberofshare": "23.15", "Eps": "(2.02 )", "Bookvalue": "8.25", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.5", "ROA": "-13.91", "ROE": "-21.76"},
    "2110": {"Numberofshare": "6.67", "Eps": "30.26", "Bookvalue": "(32.12 )", "Parallel_value": "10.00", "PE_ratio": "6.66", "PB_ratio": "-4.91", "ROA": "25.1", "ROE": "-63.72"},
    "2120": {"Numberofshare": "60.00", "Eps": "(2.71 )", "Bookvalue": "16.85", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.98", "ROA": "-12.53", "ROE": "-14.5"},
    "2130": {"Numberofshare": "30.00", "Eps": "(2.97 )", "Bookvalue": "4.63", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.46", "ROA": "-43.57", "ROE": "-83.81"},
    "2140": {"Numberofshare": "100.64", "Eps": "3.57", "Bookvalue": "9.46", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.13", "ROA": "25.94", "ROE": "46.14"},
    "2150": {"Numberofshare": "32.90", "Eps": "2.54", "Bookvalue": "24.97", "Parallel_value": "10.00", "PE_ratio": "15.01", "PB_ratio": "1.53", "ROA": "9.6", "ROE": "10.62"},
    "2160": {"Numberofshare": "44.55", "Eps": "(1.75 )", "Bookvalue": "19.08", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.8", "ROA": "-3.98", "ROE": "-9.03"},
    "2170": {"Numberofshare": "69.20", "Eps": "(12.05 )", "Bookvalue": "36.24", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "0.74", "ROA": "-17.75", "ROE": "-27.79"},
    "2180": {"Numberofshare": "11.50", "Eps": "(1.66 )", "Bookvalue": "10.97", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.72", "ROA": "-6.89", "ROE": "-14.08"},
    "2190": {"Numberofshare": "81.60", "Eps": "1.18", "Bookvalue": "18.31", "Parallel_value": "10.00", "PE_ratio": "47.27", "PB_ratio": "1.74", "ROA": "1.54", "ROE": "6.49"},
    "2200": {"Numberofshare": "200.00", "Eps": "0.55", "Bookvalue": "2.44", "Parallel_value": "1.00", "PE_ratio": "12.06", "PB_ratio": "2.5", "ROA": "13.33", "ROE": "24.84"},
    "2210": {"Numberofshare": "23.52", "Eps": "3.31", "Bookvalue": "11.94", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.69", "ROA": "6.98", "ROE": "32.37"},
    "2220": {"Numberofshare": "35.40", "Eps": "(0.63 )", "Bookvalue": "6.37", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.98", "ROA": "-6.04", "ROE": "-9.47"},
    "2222": {"Numberofshare": "242,000.00", "Eps": "1.44", "Bookvalue": "6.17", "Parallel_value": "-", "PE_ratio": "17.31", "PB_ratio": "4.41", "ROA": "13.99", "ROE": "23.59"},
    "2223": {"Numberofshare": "168.75", "Eps": "5.07", "Bookvalue": "27.16", "Parallel_value": "10.00", "PE_ratio": "22.24", "PB_ratio": "4.15", "ROA": "11.15", "ROE": "19.05"},
    "2230": {"Numberofshare": "843.20", "Eps": "0.40", "Bookvalue": "2.83", "Parallel_value": "1.00", "PE_ratio": "20.18", "PB_ratio": "2.85", "ROA": "5.38", "ROE": "15.02"},
    "2240": {"Numberofshare": "60.00", "Eps": "1.68", "Bookvalue": "9.13", "Parallel_value": "10.00", "PE_ratio": "16.16", "PB_ratio": "3.84", "ROA": "1.68", "ROE": "20.24"},
    "2250": {"Numberofshare": "679.32", "Eps": "(0.15 )", "Bookvalue": "12.66", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.07", "ROA": "-1.1", "ROE": "-1.12"},
    "2270": {"Numberofshare": "32.50", "Eps": "14.69", "Bookvalue": "53.62", "Parallel_value": "10.00", "PE_ratio": "18.05", "PB_ratio": "4", "ROA": "17.87", "ROE": "26.9"},
    "2280": {"Numberofshare": "1,000.00", "Eps": "2.46", "Bookvalue": "21.12", "Parallel_value": "10.00", "PE_ratio": "17.97", "PB_ratio": "2.03", "ROA": "6.17", "ROE": "12.04"},
    "2281": {"Numberofshare": "20.00", "Eps": "(0.94 )", "Bookvalue": "30.77", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.91", "ROA": "-0.63", "ROE": "-2.9"},
    "2282": {"Numberofshare": "20.00", "Eps": "", "Bookvalue": "13.55", "Parallel_value": "10.00", "PE_ratio": "93.5", "PB_ratio": "3.81", "ROA": "-0.89", "ROE": "-0.99"},
    "2283": {"Numberofshare": "55.50", "Eps": "5.00", "Bookvalue": "19.24", "Parallel_value": "10.00", "PE_ratio": "11.1", "PB_ratio": "2.88", "ROA": "10.89", "ROE": "27.57"},
    "2284": {"Numberofshare": "81.83", "Eps": "2.73", "Bookvalue": "3.95", "Parallel_value": "1.00", "PE_ratio": "10.5", "PB_ratio": "7.28", "ROA": "17.36", "ROE": "76.44"},
    "2285": {"Numberofshare": "51.32", "Eps": "4.62", "Bookvalue": "24.20", "Parallel_value": "10.00", "PE_ratio": "8.85", "PB_ratio": "1.69", "ROA": "10.28", "ROE": "20.82"},
    "2286": {"Numberofshare": "540.00", "Eps": "0.37", "Bookvalue": "1.47", "Parallel_value": "1.00", "PE_ratio": "10.49", "PB_ratio": "2.65", "ROA": "16.35", "ROE": "26.63"},
    "2287": {"Numberofshare": "30.00", "Eps": "1.12", "Bookvalue": "15.51", "Parallel_value": "10.00", "PE_ratio": "28.1", "PB_ratio": "1.67", "ROA": "2.17", "ROE": "7.19"},
    "2288": {"Numberofshare": "96.00", "Eps": "0.59", "Bookvalue": "1.93", "Parallel_value": "1.00", "PE_ratio": "12.82", "PB_ratio": "4.14", "ROA": "22.18", "ROE": "34.74"},
    "2290": {"Numberofshare": "562.50", "Eps": "0.14", "Bookvalue": "19.11", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.78", "ROA": "0.58", "ROE": "0.72"},
    "2300": {"Numberofshare": "37.07", "Eps": "1.80", "Bookvalue": "15.64", "Parallel_value": "10.00", "PE_ratio": "35.83", "PB_ratio": "3.67", "ROA": "5.12", "ROE": "12.21"},
    "2310": {"Numberofshare": "733.33", "Eps": "(1.17 )", "Bookvalue": "18.59", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.9", "ROA": "-4.16", "ROE": "-5.96"},
    "2320": {"Numberofshare": "63.95", "Eps": "7.08", "Bookvalue": "20.49", "Parallel_value": "10.00", "PE_ratio": "8.77", "PB_ratio": "3.03", "ROA": "15.36", "ROE": "38.04"},
    "2330": {"Numberofshare": "260.00", "Eps": "0.87", "Bookvalue": "11.89", "Parallel_value": "10.00", "PE_ratio": "31.38", "PB_ratio": "2.3", "ROA": "1.68", "ROE": "7.59"},
    "2340": {"Numberofshare": "81.25", "Eps": "0.26", "Bookvalue": "13.02", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "0.8", "ROA": "1.43", "ROE": "2.04"},
    "2350": {"Numberofshare": "1,500.00", "Eps": "(1.53 )", "Bookvalue": "6.12", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.86", "ROA": "-9.64", "ROE": "-22.18"},
    "2360": {"Numberofshare": "15.00", "Eps": "(2.16 )", "Bookvalue": "4.60", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "3.97", "ROA": "-21.06", "ROE": "-37.85"},
    "2370": {"Numberofshare": "40.00", "Eps": "2.54", "Bookvalue": "13.47", "Parallel_value": "10.00", "PE_ratio": "11.61", "PB_ratio": "2.19", "ROA": "9.64", "ROE": "20.27"},
    "2380": {"Numberofshare": "2,197.36", "Eps": "(2.16 )", "Bookvalue": "5.93", "Parallel_value": "6.85", "PE_ratio": "سالب", "PB_ratio": "1.78", "ROA": "-6.56", "ROE": "-34.15"},
    "2381": {"Numberofshare": "89.00", "Eps": "(0.85 )", "Bookvalue": "64.56", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.26", "ROA": "-0.73", "ROE": "-1.29"},
    "2382": {"Numberofshare": "1,129.06", "Eps": "0.72", "Bookvalue": "6.01", "Parallel_value": "1.00", "PE_ratio": "28.02", "PB_ratio": "3.03", "ROA": "3.08", "ROE": "12.33"},
    "3002": {"Numberofshare": "170.00", "Eps": "0.22", "Bookvalue": "11.97", "Parallel_value": "10.00", "PE_ratio": "27.58", "PB_ratio": "0.5", "ROA": "1.49", "ROE": "1.8"},
    "3003": {"Numberofshare": "140.00", "Eps": "0.92", "Bookvalue": "13.09", "Parallel_value": "10.00", "PE_ratio": "13.38", "PB_ratio": "0.94", "ROA": "6.71", "ROE": "7.11"},
    "3004": {"Numberofshare": "180.00", "Eps": "0.31", "Bookvalue": "12.57", "Parallel_value": "10.00", "PE_ratio": "26.05", "PB_ratio": "0.55", "ROA": "1.54", "ROE": "2.48"},
    "3005": {"Numberofshare": "55.00", "Eps": "0.83", "Bookvalue": "15.62", "Parallel_value": "10.00", "PE_ratio": "14.36", "PB_ratio": "0.77", "ROA": "3.91", "ROE": "5.47"},
    "3007": {"Numberofshare": "225.00", "Eps": "0.01", "Bookvalue": "1.29", "Parallel_value": "1.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.9", "ROA": "0.6", "ROE": "1.09"},
    "3008": {"Numberofshare": "226.04", "Eps": "", "Bookvalue": "0.31", "Parallel_value": "", "PE_ratio": "سالب", "PB_ratio": "6.26", "ROA": "-13.03", "ROE": "-45.4"},
    "3010": {"Numberofshare": "100.00", "Eps": "1.65", "Bookvalue": "25.78", "Parallel_value": "10.00", "PE_ratio": "14.21", "PB_ratio": "0.91", "ROA": "5.37", "ROE": "6.42"},
    "3020": {"Numberofshare": "202.50", "Eps": "2.38", "Bookvalue": "24.54", "Parallel_value": "10.00", "PE_ratio": "14.53", "PB_ratio": "1.03", "ROA": "6.53", "ROE": "9.84"},
    "3030": {"Numberofshare": "153.00", "Eps": "2.38", "Bookvalue": "14.51", "Parallel_value": "10.00", "PE_ratio": "14.56", "PB_ratio": "2.38", "ROA": "11.7", "ROE": "16.31"},
    "3040": {"Numberofshare": "110.56", "Eps": "2.35", "Bookvalue": "24.04", "Parallel_value": "10.00", "PE_ratio": "24.63", "PB_ratio": "1.76", "ROA": "8.34", "ROE": "9.61"},
    "3050": {"Numberofshare": "140.00", "Eps": "(0.35 )", "Bookvalue": "21.90", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.99", "ROA": "-1.07", "ROE": "-1.54"},
    "3060": {"Numberofshare": "157.50", "Eps": "0.66", "Bookvalue": "15.95", "Parallel_value": "10.00", "PE_ratio": "21.62", "PB_ratio": "0.9", "ROA": "3.32", "ROE": "4.08"},
    "3080": {"Numberofshare": "86.00", "Eps": "2.35", "Bookvalue": "27.22", "Parallel_value": "10.00", "PE_ratio": "8.62", "PB_ratio": "0.84", "ROA": "6.74", "ROE": "8.74"},
    "3090": {"Numberofshare": "90.00", "Eps": "0.41", "Bookvalue": "13.00", "Parallel_value": "10.00", "PE_ratio": "19.43", "PB_ratio": "0.62", "ROA": "2.52", "ROE": "3.14"},
    "3091": {"Numberofshare": "108.70", "Eps": "(0.63 )", "Bookvalue": "9.68", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.51", "ROA": "-3.32", "ROE": "-6.31"},
    "3092": {"Numberofshare": "120.00", "Eps": "1.73", "Bookvalue": "14.32", "Parallel_value": "10.00", "PE_ratio": "13.54", "PB_ratio": "1.64", "ROA": "10.75", "ROE": "11.88"},
    "4001": {"Numberofshare": "900.00", "Eps": "0.28", "Bookvalue": "1.36", "Parallel_value": "1.00", "PE_ratio": "21.99", "PB_ratio": "4.48", "ROA": "3.39", "ROE": "19.24"},
    "4002": {"Numberofshare": "200.00", "Eps": "4.11", "Bookvalue": "18.89", "Parallel_value": "10.00", "PE_ratio": "17.27", "PB_ratio": "3.76", "ROA": "14.44", "ROE": "22.38"},
    "4003": {"Numberofshare": "80.00", "Eps": "6.32", "Bookvalue": "19.78", "Parallel_value": "10.00", "PE_ratio": "12.97", "PB_ratio": "4.15", "ROA": "8.64", "ROE": "32.09"},
    "4004": {"Numberofshare": "101.58", "Eps": "5.30", "Bookvalue": "40.19", "Parallel_value": "10.00", "PE_ratio": "29.94", "PB_ratio": "3.35", "ROA": "6.84", "ROE": "14.26"},
    "4005": {"Numberofshare": "44.85", "Eps": "7.10", "Bookvalue": "41.23", "Parallel_value": "10.00", "PE_ratio": "18.59", "PB_ratio": "3.2", "ROA": "12.09", "ROE": "18.33"},
    "4006": {"Numberofshare": "45.00", "Eps": "0.55", "Bookvalue": "15.80", "Parallel_value": "10.00", "PE_ratio": "24.22", "PB_ratio": "0.84", "ROA": "1.01", "ROE": "3.54"},
    "4007": {"Numberofshare": "160.00", "Eps": "1.51", "Bookvalue": "12.53", "Parallel_value": "10.00", "PE_ratio": "17.94", "PB_ratio": "2.2", "ROA": "8.98", "ROE": "12.2"},
    "4008": {"Numberofshare": "36.00", "Eps": "1.27", "Bookvalue": "10.30", "Parallel_value": "10.00", "PE_ratio": "45.05", "PB_ratio": "2.39", "ROA": "3.92", "ROE": "13.08"},
    "4009": {"Numberofshare": "92.04", "Eps": "3.28", "Bookvalue": "20.34", "Parallel_value": "10.00", "PE_ratio": "17.87", "PB_ratio": "1.8", "ROA": "5.7", "ROE": "17.26"},
    "4011": {"Numberofshare": "57.50", "Eps": "(0.73 )", "Bookvalue": "4.27", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "2.74", "ROA": "-1.96", "ROE": "-16.07"},
    "4012": {"Numberofshare": "400.00", "Eps": "0.25", "Bookvalue": "1.53", "Parallel_value": "1.00", "PE_ratio": "14.9", "PB_ratio": "2.44", "ROA": "13.37", "ROE": "16.64"},
    "4013": {"Numberofshare": "350.00", "Eps": "6.86", "Bookvalue": "22.58", "Parallel_value": "10.00", "PE_ratio": "36.61", "PB_ratio": "11.13", "ROA": "10.97", "ROE": "31.86"},
    "4014": {"Numberofshare": "30.00", "Eps": "0.95", "Bookvalue": "16.96", "Parallel_value": "10.00", "PE_ratio": "28.32", "PB_ratio": "1.83", "ROA": "3.02", "ROE": "5.58"},
    "4015": {"Numberofshare": "70.00", "Eps": "6.63", "Bookvalue": "24.53", "Parallel_value": "10.00", "PE_ratio": "23.09", "PB_ratio": "6.24", "ROA": "24.3", "ROE": "28.92"},
    "4016": {"Numberofshare": "20.00", "Eps": "4.85", "Bookvalue": "20.81", "Parallel_value": "10.00", "PE_ratio": "21.13", "PB_ratio": "4.93", "ROA": "17.23", "ROE": "24.73"},
    "4017": {"Numberofshare": "232.00", "Eps": "1.25", "Bookvalue": "13.67", "Parallel_value": "1.00", "PE_ratio": "27.57", "PB_ratio": "2.52", "ROA": "5.2", "ROE": "9.49"},
    "4018": {"Numberofshare": "44.30", "Eps": "5.34", "Bookvalue": "43.43", "Parallel_value": "10.00", "PE_ratio": "30.21", "PB_ratio": "3.1", "ROA": "8.06", "ROE": "18.55"},
    "4019": {"Numberofshare": "250.00", "Eps": "1.06", "Bookvalue": "4.75", "Parallel_value": "1.00", "PE_ratio": "22.14", "PB_ratio": "3.83", "ROA": "11.98", "ROE": "26.43"},
    "4020": {"Numberofshare": "375.00", "Eps": "0.79", "Bookvalue": "14.13", "Parallel_value": "10.00", "PE_ratio": "16.97", "PB_ratio": "0.95", "ROA": "3.14", "ROE": "5.76"},
    "4021": {"Numberofshare": "77.00", "Eps": "0.14", "Bookvalue": "1.25", "Parallel_value": "1.00", "PE_ratio": "22.26", "PB_ratio": "4.53", "ROA": "8.3", "ROE": "11.05"},
    "4030": {"Numberofshare": "922.85", "Eps": "2.63", "Bookvalue": "16.55", "Parallel_value": "10.00", "PE_ratio": "12.49", "PB_ratio": "2", "ROA": "8.44", "ROE": "16.83"},
    "4031": {"Numberofshare": "188.00", "Eps": "2.15", "Bookvalue": "13.65", "Parallel_value": "10.00", "PE_ratio": "16.14", "PB_ratio": "2.42", "ROA": "9.42", "ROE": "15.94"},
    "4040": {"Numberofshare": "125.00", "Eps": "0.47", "Bookvalue": "7.81", "Parallel_value": "10.00", "PE_ratio": "15.71", "PB_ratio": "1.5", "ROA": "1.49", "ROE": "6.14"},
    "4050": {"Numberofshare": "70.00", "Eps": "0.92", "Bookvalue": "12.74", "Parallel_value": "10.00", "PE_ratio": "57.38", "PB_ratio": "4.14", "ROA": "0.95", "ROE": "7.38"},
    "4051": {"Numberofshare": "101.25", "Eps": "0.25", "Bookvalue": "2.03", "Parallel_value": "1.00", "PE_ratio": "21.86", "PB_ratio": "2.72", "ROA": "10.2", "ROE": "12.67"},
    "4061": {"Numberofshare": "31.50", "Eps": "(0.64 )", "Bookvalue": "7.85", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.44", "ROA": "-3.59", "ROE": "-7.79"},
    "4070": {"Numberofshare": "22.92", "Eps": "(2.29 )", "Bookvalue": "5.81", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.45", "ROA": "-16.09", "ROE": "-31.59"},
    "4071": {"Numberofshare": "55.00", "Eps": "3.42", "Bookvalue": "28.21", "Parallel_value": "10.00", "PE_ratio": "33.81", "PB_ratio": "4.1", "ROA": "1.31", "ROE": "12.8"},
    "4072": {"Numberofshare": "332.50", "Eps": "1.15", "Bookvalue": "13.68", "Parallel_value": "10.00", "PE_ratio": "45.26", "PB_ratio": "1.97", "ROA": "4.48", "ROE": "8.77"},
    "4080": {"Numberofshare": "126.39", "Eps": "(0.12 )", "Bookvalue": "8.16", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.08", "ROA": "-0.62", "ROE": "-1.4"},
    "4081": {"Numberofshare": "120.00", "Eps": "(1.05 )", "Bookvalue": "10.33", "Parallel_value": "10.00", "PE_ratio": "-9.46", "PB_ratio": "0.97", "ROA": "", "ROE": "-9.4"},
    "4082": {"Numberofshare": "71.43", "Eps": "0.01", "Bookvalue": "11.61", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "0.73", "ROA": "", "ROE": "0.12"},
    "4083": {"Numberofshare": "25.00", "Eps": "11.21", "Bookvalue": "58.45", "Parallel_value": "10.00", "PE_ratio": "10.96", "PB_ratio": "2.12", "ROA": "", "ROE": "21.29"},
    "4084": {"Numberofshare": "249.74", "Eps": "1.60", "Bookvalue": "4.40", "Parallel_value": "2.00", "PE_ratio": "13.53", "PB_ratio": "4.85", "ROA": "14.33", "ROE": "38.9"},
    "4090": {"Numberofshare": "260.46", "Eps": "1.40", "Bookvalue": "26.30", "Parallel_value": "10.00", "PE_ratio": "42.44", "PB_ratio": "1.6", "ROA": "3.65", "ROE": "5.31"},
    "4100": {"Numberofshare": "200.00", "Eps": "2.37", "Bookvalue": "19.20", "Parallel_value": "10.00", "PE_ratio": "36.01", "PB_ratio": "4.49", "ROA": "10.74", "ROE": "12.01"},
    "4110": {"Numberofshare": "600.00", "Eps": "0.04", "Bookvalue": "0.70", "Parallel_value": "1.00", "PE_ratio": "أكبر من 100", "PB_ratio": "3.23", "ROA": "2.28", "ROE": "6.46"},
    "4130": {"Numberofshare": "218.30", "Eps": "0.03", "Bookvalue": "1.05", "Parallel_value": "1.00", "PE_ratio": "67.95", "PB_ratio": "2", "ROA": "2.62", "ROE": "2.99"},
    "4140": {"Numberofshare": "194.40", "Eps": "(0.09 )", "Bookvalue": "0.59", "Parallel_value": "1.00", "PE_ratio": "سالب", "PB_ratio": "3.89", "ROA": "-12.64", "ROE": "-13.51"},
    "4141": {"Numberofshare": "12.00", "Eps": "(0.69 )", "Bookvalue": "12.31", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.74", "ROA": "-3.76", "ROE": "-5.44"},
    "4142": {"Numberofshare": "150.00", "Eps": "7.20", "Bookvalue": "21.64", "Parallel_value": "10.00", "PE_ratio": "17.12", "PB_ratio": "5.7", "ROA": "16.5", "ROE": "36.81"},
    "4143": {"Numberofshare": "40.00", "Eps": "2.11", "Bookvalue": "13.19", "Parallel_value": "10.00", "PE_ratio": "18.84", "PB_ratio": "2.61", "ROA": "11.71", "ROE": "16.36"},
    "4144": {"Numberofshare": "12.50", "Eps": "(0.37 )", "Bookvalue": "10.99", "Parallel_value": "10.00", "PE_ratio": "91.31", "PB_ratio": "6.83", "ROA": "-2.31", "ROE": "-3.11"},
    "4145": {"Numberofshare": "32.00", "Eps": "1.97", "Bookvalue": "17.81", "Parallel_value": "10.00", "PE_ratio": "13.28", "PB_ratio": "1.47", "ROA": "8.72", "ROE": "11.42"},
    "4146": {"Numberofshare": "158.00", "Eps": "0.95", "Bookvalue": "3.05", "Parallel_value": "1.00", "PE_ratio": "14.76", "PB_ratio": "4.61", "ROA": "15.31", "ROE": "34"},
    "4147": {"Numberofshare": "100.00", "Eps": "0.50", "Bookvalue": "1.86", "Parallel_value": "1.00", "PE_ratio": "15.78", "PB_ratio": "4.25", "ROA": "14.59", "ROE": "29.31"},
    "4148": {"Numberofshare": "250.00", "Eps": "0.14", "Bookvalue": "1.53", "Parallel_value": "1.00", "PE_ratio": "21.57", "PB_ratio": "1.84", "ROA": "6.44", "ROE": "9.08"},
    "4150": {"Numberofshare": "233.93", "Eps": "1.27", "Bookvalue": "17.64", "Parallel_value": "10.00", "PE_ratio": "15.63", "PB_ratio": "1.03", "ROA": "8.06", "ROE": "8.88"},
    "4160": {"Numberofshare": "6.50", "Eps": "(2.00 )", "Bookvalue": "1.70", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "20.28", "ROA": "-16.97", "ROE": "-72.62"},
    "4161": {"Numberofshare": "1,143.00", "Eps": "0.24", "Bookvalue": "1.34", "Parallel_value": "1.00", "PE_ratio": "21.17", "PB_ratio": "3.74", "ROA": "4.73", "ROE": "18.43"},
    "4162": {"Numberofshare": "60.00", "Eps": "2.66", "Bookvalue": "17.42", "Parallel_value": "10.00", "PE_ratio": "19.46", "PB_ratio": "2.98", "ROA": "7.92", "ROE": "15.56"},
    "4163": {"Numberofshare": "85.00", "Eps": "4.29", "Bookvalue": "18.25", "Parallel_value": "10.00", "PE_ratio": "11.64", "PB_ratio": "2.74", "ROA": "7.16", "ROE": "24.58"},
    "4164": {"Numberofshare": "130.00", "Eps": "6.39", "Bookvalue": "21.10", "Parallel_value": "10.00", "PE_ratio": "16.79", "PB_ratio": "4.98", "ROA": "12.92", "ROE": "31.17"},
    "4165": {"Numberofshare": "25.00", "Eps": "8.70", "Bookvalue": "23.37", "Parallel_value": "10.00", "PE_ratio": "18.61", "PB_ratio": "6.93", "ROA": "25.61", "ROE": "41.35"},
    "4170": {"Numberofshare": "57.82", "Eps": "(0.20 )", "Bookvalue": "8.39", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.81", "ROA": "-2.19", "ROE": "-2.32"},
    "4180": {"Numberofshare": "275.00", "Eps": "0.01", "Bookvalue": "1.74", "Parallel_value": "1.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.54", "ROA": "0.81", "ROE": "0.85"},
    "4190": {"Numberofshare": "1,200.00", "Eps": "0.87", "Bookvalue": "1.47", "Parallel_value": "1.00", "PE_ratio": "16.47", "PB_ratio": "9.69", "ROA": "24.15", "ROE": "59.84"},
    "4191": {"Numberofshare": "20.00", "Eps": "1.13", "Bookvalue": "12.13", "Parallel_value": "10.00", "PE_ratio": "36.81", "PB_ratio": "3.42", "ROA": "6.51", "ROE": "9.34"},
    "4192": {"Numberofshare": "350.00", "Eps": "0.17", "Bookvalue": "1.42", "Parallel_value": "1.00", "PE_ratio": "40.95", "PB_ratio": "4.79", "ROA": "7.58", "ROE": "12.4"},
    "4193": {"Numberofshare": "115.50", "Eps": "0.03", "Bookvalue": "3.29", "Parallel_value": "1.00", "PE_ratio": "أكبر من 100", "PB_ratio": "3.59", "ROA": "0.5", "ROE": "1.05"},
    "4194": {"Numberofshare": "16.00", "Eps": "3.15", "Bookvalue": "18.24", "Parallel_value": "10.00", "PE_ratio": "14.11", "PB_ratio": "2.44", "ROA": "10.34", "ROE": "16.69"},
    "4200": {"Numberofshare": "100.00", "Eps": "4.22", "Bookvalue": "16.88", "Parallel_value": "10.00", "PE_ratio": "30.96", "PB_ratio": "7.73", "ROA": "4.73", "ROE": "27.17"},
    "4210": {"Numberofshare": "80.00", "Eps": "(4.58 )", "Bookvalue": "36.34", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.24", "ROA": "-5.75", "ROE": "-11.97"},
    "4220": {"Numberofshare": "882.93", "Eps": "(0.01 )", "Bookvalue": "10.59", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.96", "ROA": "-0.06", "ROE": "-0.12"},
    "4230": {"Numberofshare": "48.27", "Eps": "(1.58 )", "Bookvalue": "8.91", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "2.43", "ROA": "-1.75", "ROE": "-25.16"},
    "4240": {"Numberofshare": "114.80", "Eps": "(4.40 )", "Bookvalue": "(12.73 )", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "-1.26", "ROA": "-11.71", "ROE": "41.2"},
    "4250": {"Numberofshare": "1,180.02", "Eps": "2.03", "Bookvalue": "13.44", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.16", "ROA": "8.79", "ROE": "16.32"},
    "4260": {"Numberofshare": "104.54", "Eps": "3.32", "Bookvalue": "28.23", "Parallel_value": "10.00", "PE_ratio": "12.06", "PB_ratio": "1.42", "ROA": "6.72", "ROE": "12.26"},
    "4261": {"Numberofshare": "65.97", "Eps": "2.79", "Bookvalue": "14.18", "Parallel_value": "10.00", "PE_ratio": "10.25", "PB_ratio": "2.02", "ROA": "6.26", "ROE": "20.66"},
    "4262": {"Numberofshare": "55.00", "Eps": "3.60", "Bookvalue": "25.60", "Parallel_value": "10.00", "PE_ratio": "9.94", "PB_ratio": "1.4", "ROA": "5.84", "ROE": "15.12"},
    "4263": {"Numberofshare": "80.00", "Eps": "8.72", "Bookvalue": "20.28", "Parallel_value": "10.00", "PE_ratio": "19.12", "PB_ratio": "8.23", "ROA": "20.05", "ROE": "46.15"},
    "4264": {"Numberofshare": "170.85", "Eps": "(3.08 )", "Bookvalue": "20.78", "Parallel_value": "10.00", "PE_ratio": "15.96", "PB_ratio": "2.5", "ROA": "-3.43", "ROE": "-20.3"},
    "4265": {"Numberofshare": "30.00", "Eps": "2.37", "Bookvalue": "19.51", "Parallel_value": "10.00", "PE_ratio": "10.55", "PB_ratio": "1.28", "ROA": "4.42", "ROE": "12.92"},
    "4270": {"Numberofshare": "65.20", "Eps": "(4.46 )", "Bookvalue": "0.20", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "43.75", "ROA": "-23.53", "ROE": "-182.05"},
    "4280": {"Numberofshare": "3,705.88", "Eps": "0.58", "Bookvalue": "15.76", "Parallel_value": "10.00", "PE_ratio": "32.55", "PB_ratio": "0.63", "ROA": "3.31", "ROE": "4.4"},
    "4290": {"Numberofshare": "65.00", "Eps": "0.23", "Bookvalue": "7.85", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "2.05", "ROA": "0.7", "ROE": "2.97"},
    "4291": {"Numberofshare": "43.00", "Eps": "3.46", "Bookvalue": "19.86", "Parallel_value": "10.00", "PE_ratio": "33.75", "PB_ratio": "5.89", "ROA": "9.8", "ROE": "18"},
    "4292": {"Numberofshare": "42.09", "Eps": "2.42", "Bookvalue": "19.57", "Parallel_value": "10.00", "PE_ratio": "24.07", "PB_ratio": "2.89", "ROA": "4.73", "ROE": "12.48"},
    "4300": {"Numberofshare": "1,080.00", "Eps": "1.05", "Bookvalue": "20.58", "Parallel_value": "10.00", "PE_ratio": "17.25", "PB_ratio": "0.88", "ROA": "2.89", "ROE": "5.24"},
    "4310": {"Numberofshare": "339.30", "Eps": "(0.10 )", "Bookvalue": "8.69", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.34", "ROA": "-0.67", "ROE": "-1.17"},
    "4320": {"Numberofshare": "93.33", "Eps": "(0.20 )", "Bookvalue": "10.19", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.52", "ROA": "-0.83", "ROE": "-1.86"},
    "4321": {"Numberofshare": "475.00", "Eps": "2.67", "Bookvalue": "32.66", "Parallel_value": "10.00", "PE_ratio": "18.22", "PB_ratio": "0.53", "ROA": "3.71", "ROE": "8.36"},
    "4322": {"Numberofshare": "500.00", "Eps": "0.59", "Bookvalue": "2.03", "Parallel_value": "1.00", "PE_ratio": "27.4", "PB_ratio": "6.83", "ROA": "5.86", "ROE": "31.74"},
    "4323": {"Numberofshare": "50.00", "Eps": "2.71", "Bookvalue": "15.36", "Parallel_value": "10.00", "PE_ratio": "12.2", "PB_ratio": "1.91", "ROA": "9", "ROE": "19.3"},
    "4324": {"Numberofshare": "200.00", "Eps": "0.17", "Bookvalue": "2.10", "Parallel_value": "1.00", "PE_ratio": "22.81", "PB_ratio": "1.68", "ROA": "4.58", "ROE": "8.47"},
    "4325": {"Numberofshare": "1,438.65", "Eps": "0.68", "Bookvalue": "11.03", "Parallel_value": "10.00", "PE_ratio": "25.33", "PB_ratio": "1.54", "ROA": "3.87", "ROE": "6.82"},
    "4326": {"Numberofshare": "300.00", "Eps": "0.87", "Bookvalue": "3.63", "Parallel_value": "1.00", "PE_ratio": "9.52", "PB_ratio": "2.27", "ROA": "9.03", "ROE": "26.67"},
    "4327": {"Numberofshare": "42.86", "Eps": "6.56", "Bookvalue": "43.34", "Parallel_value": "10.00", "PE_ratio": "8.34", "PB_ratio": "1.26", "ROA": "13.47", "ROE": "21.63"},
    "5110": {"Numberofshare": "4,166.59", "Eps": "0.96", "Bookvalue": "20.18", "Parallel_value": "10.00", "PE_ratio": "17.77", "PB_ratio": "0.85", "ROA": "0.68", "ROE": "4.8"},
    "6001": {"Numberofshare": "35.36", "Eps": "1.21", "Bookvalue": "9.50", "Parallel_value": "10.00", "PE_ratio": "30.52", "PB_ratio": "3.27", "ROA": "5.67", "ROE": "13.62"},
    "6002": {"Numberofshare": "64.68", "Eps": "(1.20 )", "Bookvalue": "13.13", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.12", "ROA": "-4.7", "ROE": "-8.73"},
    "6004": {"Numberofshare": "82.00", "Eps": "3.82", "Bookvalue": "19.21", "Parallel_value": "10.00", "PE_ratio": "19.79", "PB_ratio": "3.59", "ROA": "10.22", "ROE": "20.72"},
    "6010": {"Numberofshare": "301.64", "Eps": "1.30", "Bookvalue": "15.28", "Parallel_value": "10.00", "PE_ratio": "13.14", "PB_ratio": "1.11", "ROA": "6.53", "ROE": "8.83"},
    "6012": {"Numberofshare": "7.31", "Eps": "(8.85 )", "Bookvalue": "2.34", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "7.61", "ROA": "-38.88", "ROE": "-131.93"},
    "6013": {"Numberofshare": "3.00", "Eps": "(1.72 )", "Bookvalue": "5.68", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "16.9", "ROA": "-7.38", "ROE": "-26.29"},
    "6014": {"Numberofshare": "25.50", "Eps": "1.87", "Bookvalue": "11.67", "Parallel_value": "10.00", "PE_ratio": "23.53", "PB_ratio": "3.76", "ROA": "7.2", "ROE": "15.92"},
    "6015": {"Numberofshare": "8,423.63", "Eps": "", "Bookvalue": "0.22", "Parallel_value": "", "PE_ratio": "19.38", "PB_ratio": "8.68", "ROA": "13.52", "ROE": "49.61"},
    "6016": {"Numberofshare": "56.00", "Eps": "0.19", "Bookvalue": "1.43", "Parallel_value": "1.00", "PE_ratio": "37.66", "PB_ratio": "5.12", "ROA": "5.86", "ROE": "14.49"},
    "6017": {"Numberofshare": "209.84", "Eps": "", "Bookvalue": "6.39", "Parallel_value": "", "PE_ratio": "23.05", "PB_ratio": "1.74", "ROA": "3.46", "ROE": "5.65"},
    "6018": {"Numberofshare": "114.40", "Eps": "0.36", "Bookvalue": "2.36", "Parallel_value": "1.00", "PE_ratio": "17.06", "PB_ratio": "2.85", "ROA": "4.73", "ROE": "18.92"},
    "6019": {"Numberofshare": "102.40", "Eps": "1.27", "Bookvalue": "12.58", "Parallel_value": "10.00", "PE_ratio": "13.76", "PB_ratio": "1.65", "ROA": "7.53", "ROE": "10.66"},
    "6020": {"Numberofshare": "30.00", "Eps": "0.14", "Bookvalue": "10.35", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.34", "ROA": "1.03", "ROE": "1.35"},
    "6040": {"Numberofshare": "39.17", "Eps": "(2.45 )", "Bookvalue": "2.21", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "3.09", "ROA": "-26.75", "ROE": "-72.01"},
    "6050": {"Numberofshare": "6.70", "Eps": "(3.78 )", "Bookvalue": "7.51", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "5.77", "ROA": "-15.74", "ROE": "-40.29"},
    "6060": {"Numberofshare": "30.00", "Eps": "(0.28 )", "Bookvalue": "11.68", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.09", "ROA": "-1.96", "ROE": "-2.34"},
    "6070": {"Numberofshare": "30.00", "Eps": "2.71", "Bookvalue": "26.63", "Parallel_value": "10.00", "PE_ratio": "18.81", "PB_ratio": "1.91", "ROA": "6.61", "ROE": "10.46"},
    "6090": {"Numberofshare": "50.00", "Eps": "0.06", "Bookvalue": "6.19", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "1.42", "ROA": "0.55", "ROE": "0.94"},
    "7010": {"Numberofshare": "5,000.00", "Eps": "2.97", "Bookvalue": "16.68", "Parallel_value": "10.00", "PE_ratio": "14.93", "PB_ratio": "2.56", "ROA": "9.32", "ROE": "17.16"},
    "7020": {"Numberofshare": "770.00", "Eps": "4.50", "Bookvalue": "26.40", "Parallel_value": "10.00", "PE_ratio": "15.21", "PB_ratio": "2.56", "ROA": "8.55", "ROE": "17.68"},
    "7030": {"Numberofshare": "898.73", "Eps": "0.67", "Bookvalue": "12.10", "Parallel_value": "10.00", "PE_ratio": "17.21", "PB_ratio": "0.96", "ROA": "2.12", "ROE": "5.59"},
    "7040": {"Numberofshare": "33.99", "Eps": "7.52", "Bookvalue": "28.01", "Parallel_value": "10.00", "PE_ratio": "12.44", "PB_ratio": "3.3", "ROA": "15.08", "ROE": "30.79"},
    "7200": {"Numberofshare": "30.00", "Eps": "3.20", "Bookvalue": "11.53", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "14.45", "ROA": "3.44", "ROE": "25.03"},
    "7201": {"Numberofshare": "100.00", "Eps": "(0.10 )", "Bookvalue": "1.23", "Parallel_value": "1.00", "PE_ratio": "سالب", "PB_ratio": "3.02", "ROA": "-5.98", "ROE": "-8.78"},
    "7202": {"Numberofshare": "120.00", "Eps": "12.52", "Bookvalue": "35.73", "Parallel_value": "10.00", "PE_ratio": "15.53", "PB_ratio": "5.52", "ROA": "12.04", "ROE": "36.23"},
    "7203": {"Numberofshare": "80.00", "Eps": "26.13", "Bookvalue": "45.26", "Parallel_value": "10.00", "PE_ratio": "21.06", "PB_ratio": "11.75", "ROA": "19.5", "ROE": "46.9"},
    "7204": {"Numberofshare": "330.00", "Eps": "0.41", "Bookvalue": "2.04", "Parallel_value": "1.00", "PE_ratio": "17.21", "PB_ratio": "3.44", "ROA": "8.73", "ROE": "22.06"},
    "7211": {"Numberofshare": "60.00", "Eps": "", "Bookvalue": "2.49", "Parallel_value": "", "PE_ratio": "30.25", "PB_ratio": "8.89", "ROA": "12.91", "ROE": "32.58"},
    "8010": {"Numberofshare": "", "Eps": "7.35", "Bookvalue": "35.72", "Parallel_value": "10.00", "PE_ratio": "17.35", "PB_ratio": "3.57", "ROA": "", "ROE": "22.43"},
    "8012": {"Numberofshare": "", "Eps": "0.60", "Bookvalue": "15.26", "Parallel_value": "10.00", "PE_ratio": "19.25", "PB_ratio": "0.76", "ROA": "", "ROE": "4.02"},
    "8020": {"Numberofshare": "", "Eps": "0.43", "Bookvalue": "9.25", "Parallel_value": "10.00", "PE_ratio": "أكبر من 100", "PB_ratio": "0.98", "ROA": "", "ROE": "4.85"},
    "8030": {"Numberofshare": "", "Eps": "0.30", "Bookvalue": "11.53", "Parallel_value": "10.00", "PE_ratio": "47.81", "PB_ratio": "1.23", "ROA": "", "ROE": "3.13"},
    "8040": {"Numberofshare": "", "Eps": "0.12", "Bookvalue": "12.06", "Parallel_value": "10.00", "PE_ratio": "75.51", "PB_ratio": "0.77", "ROA": "", "ROE": "1.04"},
    "8050": {"Numberofshare": "", "Eps": "(3.05 )", "Bookvalue": "9.00", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.88", "ROA": "", "ROE": "-34.93"},
    "8060": {"Numberofshare": "", "Eps": "(1.38 )", "Bookvalue": "13.09", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.73", "ROA": "", "ROE": "-10.06"},
    "8070": {"Numberofshare": "", "Eps": "(0.55 )", "Bookvalue": "20.45", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.52", "ROA": "", "ROE": "-2.66"},
    "8100": {"Numberofshare": "", "Eps": "0.74", "Bookvalue": "13.84", "Parallel_value": "10.00", "PE_ratio": "11.86", "PB_ratio": "0.63", "ROA": "", "ROE": "5.56"},
    "8120": {"Numberofshare": "", "Eps": "(1.82 )", "Bookvalue": "12.40", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.94", "ROA": "", "ROE": "-13.99"},
    "8150": {"Numberofshare": "", "Eps": "(1.41 )", "Bookvalue": "7.64", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.85", "ROA": "", "ROE": "-17.26"},
    "8160": {"Numberofshare": "", "Eps": "(0.85 )", "Bookvalue": "10.77", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.78", "ROA": "", "ROE": "-7.68"},
    "8170": {"Numberofshare": "", "Eps": "(4.89 )", "Bookvalue": "8.99", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.71", "ROA": "", "ROE": "-42.1"},
    "8180": {"Numberofshare": "", "Eps": "(2.34 )", "Bookvalue": "11.40", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.88", "ROA": "", "ROE": "-18.93"},
    "8190": {"Numberofshare": "", "Eps": "(4.80 )", "Bookvalue": "2.47", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.25", "ROA": "", "ROE": "-104.14"},
    "8200": {"Numberofshare": "", "Eps": "0.84", "Bookvalue": "13.10", "Parallel_value": "10.00", "PE_ratio": "32.47", "PB_ratio": "2.07", "ROA": "", "ROE": "7.36"},
    "8210": {"Numberofshare": "", "Eps": "7.19", "Bookvalue": "37.82", "Parallel_value": "10.00", "PE_ratio": "25.97", "PB_ratio": "4.79", "ROA": "", "ROE": "19.94"},
    "8230": {"Numberofshare": "", "Eps": "4.55", "Bookvalue": "25.36", "Parallel_value": "10.00", "PE_ratio": "24.31", "PB_ratio": "4.36", "ROA": "", "ROE": "19.71"},
    "8240": {"Numberofshare": "", "Eps": "0.27", "Bookvalue": "11.92", "Parallel_value": "10.00", "PE_ratio": "70.38", "PB_ratio": "1.57", "ROA": "", "ROE": "2.28"},
    "8250": {"Numberofshare": "", "Eps": "2.40", "Bookvalue": "22.89", "Parallel_value": "10.00", "PE_ratio": "10.48", "PB_ratio": "1.1", "ROA": "", "ROE": "11.01"},
    "8260": {"Numberofshare": "", "Eps": "(4.02 )", "Bookvalue": "5.50", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.71", "ROA": "", "ROE": "-61.94"},
    "8280": {"Numberofshare": "", "Eps": "0.67", "Bookvalue": "11.97", "Parallel_value": "10.00", "PE_ratio": "15.77", "PB_ratio": "0.88", "ROA": "", "ROE": "5.8"},
    "8300": {"Numberofshare": "", "Eps": "0.93", "Bookvalue": "16.45", "Parallel_value": "10.00", "PE_ratio": "13.66", "PB_ratio": "0.77", "ROA": "", "ROE": "5.85"},
    "8310": {"Numberofshare": "", "Eps": "(0.31 )", "Bookvalue": "7.23", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "0.82", "ROA": "", "ROE": "-4.26"},
    "8311": {"Numberofshare": "", "Eps": "(0.29 )", "Bookvalue": "6.81", "Parallel_value": "10.00", "PE_ratio": "سالب", "PB_ratio": "1.3", "ROA": "", "ROE": "-4.18"},
    "8313": {"Numberofshare": "77.51", "Eps": "3.18", "Bookvalue": "9.10", "Parallel_value": "1.00", "PE_ratio": "45.23", "PB_ratio": "15.26", "ROA": "21.65", "ROE": "44.06"},

}

# Arabic non-numeric P/E values that mean "not applicable"
_PE_NON_NUMERIC = {"سالب", "أكبر من 100", "-", ""}


def _safe_float(value: str) -> float | None:
    """Parse a string to float; return None if empty or non-numeric."""
    if value is None:
        return None
    value = str(value).strip()
    if not value or value in _PE_NON_NUMERIC or value == "-":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _enrich_with_STOCKS(ticker: str, info: dict) -> None:
    """
    Enrich the info dict with STOCKS static data.
    Priority: STOCKS data overrides yfinance for fundamental fields.
    Falls back to yfinance if STOCKS data is unavailable or empty.

    Args:
        ticker: e.g. "2222.SR" or "2222"
        info: dict from yfinance .info — will be modified in-place
    """
    # Strip ".SR" suffix to get pure Tadawul code
    code = ticker.replace(".SR", "").strip()

    # Look up in static data
    STOCKS = STOCKS_STATIC_DATA.get(code)
    if not STOCKS:
        logger.info(f"STOCKS static: no data for ticker {code}, using yfinance only")
        # ── Ensure EPS formatted field exists even without STOCKS ──
        _ensure_eps_formatted(info)
        return

    logger.info(f"STOCKS static: found data for ticker {code}")

    # ────────────────────────────────────────────────────────#
    # 1. ربح السهم (EPS) — Earnings Per Share
    # ────────────────────────────────────────────────────────#
    eps = _safe_float(STOCKS.get("Eps"))
    if eps is not None:
        info["trailingEps"] = eps
        if eps < 0:
            info["trailingEpsFormatted"] = f"({abs(eps)})"
        else:
            info["trailingEpsFormatted"] = str(eps)
        logger.info(f"✓ STOCKS EPS for {ticker}: {eps}")
    else:
        # STOCKS EPS is empty → fall back to yfinance
        _ensure_eps_formatted(info)
        logger.info(f"STOCKS EPS empty for {ticker}, using yfinance fallback")
    # # ────────────────────────────────────────────────────────#
    # # roa
    # # ────────────────────────────────────────────────────────#
    # eps = _safe_float(STOCKS.get("Eps"))
    # if eps is not None:
    #     info["trailingEps"] = eps
    #     if eps < 0:
    #         info["trailingEpsFormatted"] = f"({abs(eps)})"
    #     else:
    #         info["trailingEpsFormatted"] = str(eps)
    #     logger.info(f"✓ STOCKS EPS for {ticker}: {eps}")
    # else:
    #     # STOCKS EPS is empty → fall back to yfinance
    #     _ensure_eps_formatted(info)
    #     logger.info(f"STOCKS EPS empty for {ticker}, using yfinance fallback")
        
    # ────────────────────────────────────────────────────────
    # 2. القيمة الدفترية (Book Value)
    # ────────────────────────────────────────────────────────
    bv = _safe_float(STOCKS.get("Bookvalue"))
    if bv is not None:
        info["bookValue"] = bv
        logger.info(f"✓ STOCKS BookValue for {ticker}: {bv}")

    # ────────────────────────────────────────────────────────
    # 3. مكرر الربح (P/E Ratio)
    # ────────────────────────────────────────────────────────
    pe_raw = STOCKS.get("PE_ratio", "").strip()
    pe = _safe_float(pe_raw)
    if pe is not None and pe > 0:
        info["trailingPE"] = pe
        logger.info(f"✓ STOCKS P/E for {ticker}: {pe}")
    elif pe_raw == "سالب":
        # Negative earnings → store as indicator
        info["trailingPE"] = None
        info["trailingPE_display"] = "سالب"
        logger.info(f"✓ STOCKS P/E for {ticker}: سالب (negative earnings)")
    elif pe_raw == "أكبر من 100":
        info["trailingPE_display"] = "أكبر من 100"
        logger.info(f"✓ STOCKS P/E for {ticker}: أكبر من 100")

    # ────────────────────────────────────────────────────────
    # 4. مضاعف القيمة الدفترية (P/B Ratio)
    # ────────────────────────────────────────────────────────
    pb = _safe_float(STOCKS.get("PB_ratio"))
    if pb is not None:
        info["priceToBook"] = pb
        logger.info(f"✓ STOCKS P/B for {ticker}: {pb}")

    # ────────────────────────────────────────────────────────
    # 5. عدد الأسهم (Shares Outstanding) — in millions
    # ────────────────────────────────────────────────────────
    shares = _safe_float(STOCKS.get("Numberofshare"))
    if shares is not None:
        # Convert from millions to actual count
        shares_actual = shares * 1_000_000
        info["sharesOutstanding"] = shares_actual
        info["floatShares"] = shares_actual
        logger.info(f"✓ STOCKS Shares for {ticker}: {shares}M → {shares_actual}")

        # ── Recalculate Market Cap if we have price ──
        price = _get_current_price(info)
        if price and price > 0:
            info["marketCap"] = price * shares_actual
            logger.info(f"✓ STOCKS MarketCap recalculated for {ticker}: {info['marketCap']}")

    # ────────────────────────────────────────────────────────
    # 6. القيمة الاسمية (Par/Nominal Value)
    # ────────────────────────────────────────────────────────
    par = _safe_float(STOCKS.get("Parallel_value"))
    if par is not None:
        info["parValue"] = par

    # ────────────────────────────────────────────────────────
    # 7. Recalculate P/E if STOCKS didn't provide it but we have EPS
    # ────────────────────────────────────────────────────────
    if not info.get("trailingPE") and not info.get("trailingPE_display"):
        eps_val = info.get("trailingEps")
        if eps_val and eps_val != 0:
            price = _get_current_price(info)
            if price and price > 0:
                try:
                    info["trailingPE"] = round(price / float(eps_val), 4)
                except Exception:
                    pass

    # ────────────────────────────────────────────────────────
    # 8. Recalculate P/B if missing but we have Book Value
    # ────────────────────────────────────────────────────────
    if not info.get("priceToBook"):
        bv_val = info.get("bookValue")
        if bv_val and float(bv_val) != 0:
            price = _get_current_price(info)
            if price and price > 0:
                try:
                    info["priceToBook"] = round(price / float(bv_val), 4)
                except Exception:
                    pass
    # ────────────────────────────────────────────────────────
    # 99. ROA — العائد على الأصول
    # ────────────────────────────────────────────────────────
    roa_val = _safe_float(STOCKS.get("ROA"))
    if roa_val is not None:
        # STOCKS stores as percentage (e.g. -0.35 means -0.35%)
        # Convert to decimal for consistency with yfinance format
        info["returnOnAssets"] = roa_val / 100.0
        logger.info(f"✓ STOCKS ROA for {ticker}: {roa_val}%")
    # ────────────────────────────────────────────────────────
    # 88. ROE — العائد على حقوق المساهمين
    # ────────────────────────────────────────────────────────
    roe_val = _safe_float(STOCKS.get("ROE"))
    if roe_val is not None:
        # STOCKS stores as percentage (e.g. 16.91 means 16.91%)
        # Convert to decimal for consistency with yfinance format
        info["returnOnEquity"] = roe_val / 100.0
        logger.info(f"✓ STOCKS ROE for {ticker}: {roe_val}%")  
    # ────────────────────────────────────────────────────────
    # 9. Defaults
    # ────────────────────────────────────────────────────────
    if not info.get("currency"):
        info["currency"] = "SAR"
    if not info.get("exchange"):
        info["exchange"] = "Tadawul"

    logger.info(f"STOCKS enrichment complete for {ticker}")


def _ensure_eps_formatted(info: dict) -> None:
    """
    Ensure trailingEpsFormatted exists in info.
    Uses yfinance trailingEps if available, otherwise sets 'لاحقا'.
    """
    if info.get("trailingEpsFormatted"):
        return  # Already set

    yahoo_eps = info.get("trailingEps")
    if yahoo_eps is not None:
        try:
            yahoo_eps = float(yahoo_eps)
            if yahoo_eps < 0:
                info["trailingEpsFormatted"] = f"({abs(yahoo_eps)})"
            else:
                info["trailingEpsFormatted"] = str(yahoo_eps)
        except (ValueError, TypeError):
            info["trailingEpsFormatted"] = "لاحقا"
    else:
        info["trailingEpsFormatted"] = "لاحقا"


def _get_current_price(info: dict) -> float | None:
    """Extract current price from info dict."""
    for key in ("currentPrice", "regularMarketPrice", "previousClose"):
        val = info.get(key)
        if val is not None:
            try:
                return float(val)
            except (ValueError, TypeError):
                continue
    return None

###########################################    
#argamend###


# ─────────────────────────────────────────────────────────────
# 4. PDF THEME CONSTANTS
# ─────────────────────────────────────────────────────────────
NAVY_HEX, TEAL_HEX, GREEN_HEX = '#1B2A4A', '#00897B', '#4CAF50'
RED_HEX, ORANGE_HEX, LGRAY_HEX = '#E53935', '#FF9800', '#F0F3F7'
DGRAY_HEX, TXTDARK_HEX, WHITE_HEX = '#5A6272', '#1A1A2E', '#FFFFFF'
BLUE_HEX, VIOLET_HEX, BLACK_HEX = '#2196F3', '#C620F8', '#000000'


NAVY, TEAL, GREEN = HexColor(NAVY_HEX), HexColor(TEAL_HEX), HexColor(GREEN_HEX)
RED, ORANGE, LGRAY = HexColor(RED_HEX), HexColor(ORANGE_HEX), HexColor(LGRAY_HEX)
DGRAY, TXTDARK, WHITE = HexColor(DGRAY_HEX), HexColor(TXTDARK_HEX), HexColor(WHITE_HEX)
BLUE, VILOET, BLACK = HexColor(BLUE_HEX), HexColor(VIOLET_HEX) , HexColor(BLACK_HEX)

PAGE_W, PAGE_H = A4
MG = 18 * mm
CW = PAGE_W - 2 * MG

# ─────────────────────────────────────────────────────────────
# 5. NUMBER / PERCENT FORMATTERS
# ─────────────────────────────────────────────────────────────
def fmt_n(v, d=2):
    if v is None:
        return '-', None
    try:
        v = float(v)
        av = abs(v)
        if av >= 1e12:
            return f'{v/1e12:.{d}f} T', None
        if av >= 1e9:
            return f'{v/1e9:.{d}f} B', None
        if av >= 1e6:
            return f'{v/1e6:.{d}f} M', None
        return f'{v:,.{d}f}', RED if v < 0 else None
    except Exception:
        return '-', None


def fmt_p(v):
    if v is None:
        return '-', None
    try:
        fv = float(v)
        if abs(fv) <= 1:
            return f'{fv*100:.2f}%', RED if fv < 0 else None
        return f'{fv:.2f}%', RED if fv < 0 else None
    except Exception:
        return '-', None


def chart_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=160, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return buf

# ─────────────────────────────────────────────────────────────
# 6. STOCK DATA & INDICATORS
# ─────────────────────────────────────────────────────────────
def fetch_data(ticker):
    """Fetch price data + supplement every info field from raw data for Saudi stocks."""
    try:
        stk = yf.Ticker(ticker)
        df = stk.history(period='1y')
        if df.empty:
            return None, None, {}
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df2 = stk.history(period='2y')
        if isinstance(df2.columns, pd.MultiIndex):
            df2.columns = df2.columns.get_level_values(0)
        try:
            info = stk.info or {}
        except Exception:
            info = {}

        price_now = float(df['Close'].iloc[-1])

        try:
            fi = stk.fast_info
            for ikey, attr in [
                ('marketCap','market_cap'), ('sharesOutstanding','shares'),
                ('fiftyTwoWeekHigh','fifty_two_week_high'),
                ('fiftyTwoWeekLow','fifty_two_week_low'),
                ('currency','currency'), ('exchange','exchange'),
            ]:
                if not info.get(ikey):
                    try:
                        v = getattr(fi, attr, None)
                        if v is not None: info[ikey] = v
                    except Exception: pass
            if not info.get('floatShares'):
                try:
                    v = getattr(fi, 'float_shares', None)
                    if v is not None: info['floatShares'] = v
                except Exception: pass
        except Exception: pass

        try:
            tail252 = df2['High'].tail(252) if len(df2) >= 252 else df['High']
            tail252l = df2['Low'].tail(252) if len(df2) >= 252 else df['Low']
            info['fiftyTwoWeekHigh'] = float(tail252.max())
            info['fiftyTwoWeekLow']  = float(tail252l.min())
        except Exception: pass

        if ticker.endswith('.SR'):
            if not info.get('currency'): info['currency'] = 'SAR'
            if not info.get('exchange'): info['exchange'] = 'Tadawul'

        sec, ind = get_sector_industry(ticker)
        if sec and not info.get('sector'):   info['sector']   = sec
        if ind and not info.get('industry'): info['industry'] = ind

        if not info.get('averageVolume'):
            try: info['averageVolume'] = int(df['Volume'].mean())
            except Exception: pass

        if not info.get('beta'):
            try:
                mkt = yf.Ticker('^TASI.SR').history(period='1y')['Close']
                stk_ret = df['Close'].pct_change().dropna()
                mkt_ret = mkt.pct_change().dropna()
                aligned  = pd.concat([stk_ret, mkt_ret], axis=1, join='inner').dropna()
                if len(aligned) > 30:
                    cov = aligned.cov().iloc[0,1]
                    var = aligned.iloc[:,1].var()
                    if var > 0: info['beta'] = round(cov / var, 3)
            except Exception: pass

        try:
            divs = stk.dividends
            if divs is not None and len(divs) > 0:
                cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.DateOffset(years=1)
                annual_div = float(divs[divs.index >= cutoff].sum())
                if annual_div > 0:
                    if not info.get('dividendRate'): info['dividendRate'] = annual_div
                    if not info.get('dividendYield'): info['dividendYield'] = annual_div / price_now
        except Exception: pass

        fin_ok = bs_ok = False
        rev = ni = equity = total_assets = curr_assets = curr_liab = inventory = None
        try:
            fin = stk.financials
            bs  = stk.balance_sheet
            fin_ok = not fin.empty
            bs_ok  = not bs.empty

            def _fv(frame, *cands):
                for c in cands:
                    ks = [k for k in frame.index if c.lower() in str(k).lower()]
                    if ks:
                        try: return float(frame.loc[ks[0]].iloc[0])
                        except Exception: continue
                return None

            if fin_ok:
                rev = _fv(fin, 'Total Revenue')
                ni  = _fv(fin, 'Net Income Common Stockholders', 'Net Income')
                op_inc = _fv(fin, 'Operating Income')
                gross  = _fv(fin, 'Gross Profit')
                ebitda = _fv(fin, 'EBITDA', 'Normalized EBITDA')

                if rev and not info.get('totalRevenue'):      info['totalRevenue']      = rev
                if ni  and not info.get('netIncomeToCommon'): info['netIncomeToCommon'] = ni
                if ebitda and not info.get('ebitda'):         info['ebitda']            = ebitda
                if rev and rev != 0:
                    if gross   and not info.get('grossMargins'):    info['grossMargins']    = gross / rev
                    if op_inc  and not info.get('operatingMargins'): info['operatingMargins'] = op_inc / rev
                    if ni      and not info.get('profitMargins'):    info['profitMargins']    = ni / rev

            if bs_ok:
                equity      = _fv(bs, 'Stockholders Equity', 'Common Stock Equity',
                                      'Total Equity Gross Minority Interest')
                total_assets = _fv(bs, 'Total Assets')
                curr_assets  = _fv(bs, 'Current Assets')
                curr_liab    = _fv(bs, 'Current Liabilities')
                inventory    = _fv(bs, 'Inventory')
                cash_val     = _fv(bs, 'Cash Cash Equivalents And Short Term Investments',
                                       'Cash And Cash Equivalents')
                debt_val     = _fv(bs, 'Total Debt', 'Long Term Debt And Capital Lease Obligation',
                                       'Long Term Debt')
                if cash_val and not info.get('totalCash'):  info['totalCash']  = cash_val
                if debt_val and not info.get('totalDebt'):  info['totalDebt']  = debt_val

                shares_out = info.get('sharesOutstanding')

                if equity and shares_out and not info.get('bookValue'):
                    try: info['bookValue'] = equity / float(shares_out)
                    except Exception: pass

                if equity and shares_out and not info.get('priceToBook'):
                    try:
                        bps = equity / float(shares_out)
                        if bps > 0: info['priceToBook'] = price_now / bps
                    except Exception: pass

                if equity and ni is not None and equity != 0 and not info.get('returnOnEquity'):
                    info['returnOnEquity'] = ni / abs(equity)
                if total_assets and ni is not None and total_assets != 0 and not info.get('returnOnAssets'):
                    info['returnOnAssets'] = ni / abs(total_assets)

                if curr_assets and curr_liab and curr_liab != 0:
                    if not info.get('currentRatio'):
                        info['currentRatio'] = round(curr_assets / curr_liab, 2)
                    if not info.get('quickRatio'):
                        num = curr_assets - (inventory or 0)
                        info['quickRatio'] = round(num / curr_liab, 2)

                if debt_val and equity and equity != 0 and not info.get('debtToEquity'):
                    info['debtToEquity'] = round((debt_val / abs(equity)) * 100, 2)

            shares_out = info.get('sharesOutstanding')
            if fin_ok and ni is not None and shares_out and float(shares_out) > 0:
                eps = ni / float(shares_out)
                if not info.get('trailingEps'): info['trailingEps'] = eps
                if not info.get('trailingPE') and eps != 0:
                    info['trailingPE'] = price_now / eps

            mktcap   = info.get('marketCap', 0) or 0
            tot_debt = info.get('totalDebt', 0) or 0
            tot_cash = info.get('totalCash', 0) or 0
            ev = mktcap + tot_debt - tot_cash
            if ev > 0:
                ebitda_v = info.get('ebitda')
                if ebitda_v and ebitda_v != 0 and not info.get('enterpriseToEbitda'):
                    info['enterpriseToEbitda'] = ev / ebitda_v
                rev_v = info.get('totalRevenue')
                if rev_v and rev_v != 0:
                    if not info.get('enterpriseToRevenue'):
                        info['enterpriseToRevenue'] = ev / rev_v
                    if not info.get('priceToSalesTrailing12Months') and mktcap > 0:
                        info['priceToSalesTrailing12Months'] = mktcap / rev_v

            div_rate = info.get('dividendRate')
            eps_v    = info.get('trailingEps')
            if div_rate and eps_v and eps_v > 0 and not info.get('payoutRatio'):
                info['payoutRatio'] = div_rate / eps_v

            if not info.get('floatShares') and info.get('sharesOutstanding'):
                info['floatShares'] = info['sharesOutstanding']

        except Exception as e:
            logger.warning(f"fetch_data supplement error: {e}")

# ── STOCKS enrichment: overrides yfinance fundamental fields ──
        try:
            _enrich_with_STOCKS(ticker, info)
        except Exception as _ae:
            logger.warning(f"STOCKS enrichment skipped: {_ae}")

        # ── YF FALLBACKS (activate only if STOCKS didn't populate these) ──

        # 1. حجم التداول
        if not info.get('volume') and len(df) > 0 and 'Volume' in df.columns:
            try:
                info['volume'] = float(df['Volume'].iloc[-1])
            except Exception:
                pass

        # 2. قيمة التداول = الحجم × سعر الإغلاق
        if not info.get('tradingValue') and len(df) > 0:
            try:
                vol_last   = float(df['Volume'].iloc[-1])
                close_last = float(df['Close'].iloc[-1])
                if vol_last > 0 and close_last > 0:
                    info['tradingValue'] = vol_last * close_last
            except Exception:
                pass

        # 3. ربحية السهم — pull directly from stk.info first, then compute
        if not info.get('trailingEps'):
            try:
                eps_raw = stk.info.get('trailingEps')
                if eps_raw is not None:
                    info['trailingEps'] = float(eps_raw)
            except Exception:
                pass
            # still missing → derive from net income ÷ shares (already done above but as safety net)
            if not info.get('trailingEps'):
                try:
                    ni_val     = info.get('netIncomeToCommon')
                    shares_val = info.get('sharesOutstanding')
                    if ni_val and shares_val and float(shares_val) > 0:
                        info['trailingEps'] = float(ni_val) / float(shares_val)
                except Exception:
                    pass

        # 4. عدد الصفقات — yfinance has no direct field; estimate if possible
        if not info.get('tradesCount'):
            try:
                # Some brokers report avgBidAskSpread or similar — not available in yf.
                # Best estimate: dollar_volume ÷ assumed average trade size (10,000 SAR)
                trading_val = info.get('tradingValue')
                if trading_val and trading_val > 0:
                    avg_trade_size = 10_000  # SAR — reasonable Tadawul estimate
                    info['tradesCount'] = int(trading_val / avg_trade_size)
            except Exception:
                pass

        return df, df2, info
    except Exception as e:
        logger.error(f"fetch_data error: {e}")
        return None, None, {}

# ^^^ fetch_data ENDS HERE ^^^
# ─────────────────────────────────────────────────────────────
# SUPERTREND HELPER (must be OUTSIDE fetch_data, at module level)
# ─────────────────────────────────────────────────────────────
def _compute_supertrend(df, period=10, multiplier=3.0):
    """Compute Supertrend indicator. Returns (supertrend_series, direction_series).
       direction: 1 = bullish, -1 = bearish."""
    h = df['High'].values.astype(float)
    l = df['Low'].values.astype(float)
    c = df['Close'].values.astype(float)
    n = len(c)
    if n == 0:
        empty = pd.Series(dtype=float, index=df.index)
        return empty, empty.astype(int)
    tr = np.zeros(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    atr = pd.Series(tr).rolling(period, min_periods=1).mean().values
    hl2 = (h + l) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr
    upper_band = np.zeros(n)
    lower_band = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n, dtype=int)
    upper_band[0] = upper_basic[0]
    lower_band[0] = lower_basic[0]
    if c[0] <= upper_band[0]:
        supertrend[0] = upper_band[0]; direction[0] = -1
    else:
        supertrend[0] = lower_band[0]; direction[0] = 1
    for i in range(1, n):
        if upper_basic[i] < upper_band[i - 1] or c[i - 1] > upper_band[i - 1]:
            upper_band[i] = upper_basic[i]
        else:
            upper_band[i] = upper_band[i - 1]
        if lower_basic[i] > lower_band[i - 1] or c[i - 1] < lower_band[i - 1]:
            lower_band[i] = lower_basic[i]
        else:
            lower_band[i] = lower_band[i - 1]
        if supertrend[i - 1] == upper_band[i - 1]:
            if c[i] > upper_band[i]:
                supertrend[i] = lower_band[i]; direction[i] = 1
            else:
                supertrend[i] = upper_band[i]; direction[i] = -1
        else:
            if c[i] < lower_band[i]:
                supertrend[i] = upper_band[i]; direction[i] = -1
            else:
                supertrend[i] = lower_band[i]; direction[i] = 1
    return (pd.Series(supertrend, index=df.index),
            pd.Series(direction, index=df.index))

####معايير المؤشرات####
def compute_indicators(df):
    d = df.copy()
    c, h, l, v = d['Close'], d['High'], d['Low'], d['Volume']
    d['SMA7'] = c.rolling(7, min_periods=1).mean()    
    d['SMA20'] = c.rolling(20, min_periods=1).mean()
    d['SMA50'] = c.rolling(50, min_periods=1).mean()
    d['SMA100'] = c.rolling(100, min_periods=1).mean()
    d['SMA200'] = c.rolling(200, min_periods=1).mean()
    d['EMA7'] = c.ewm(span=7, adjust=False, min_periods=1).mean()
    d['EMA20'] = c.ewm(span=20, adjust=False, min_periods=1).mean()
    d['EMA50'] = c.ewm(span=50, adjust=False, min_periods=1).mean()
    d['EMA100'] = c.ewm(span=100, adjust=False, min_periods=1).mean()
    d['EMA200'] = c.ewm(span=200, adjust=False, min_periods=1).mean()
    d['EMA12'] = c.ewm(span=12, adjust=False, min_periods=1).mean()
    d['EMA26'] = c.ewm(span=26, adjust=False, min_periods=1).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d['RSI'] = 100 - 100 / (1 + rs)
    d['MACD'] = d['EMA12'] - d['EMA26']
    d['MACD_Sig'] = d['MACD'].ewm(span=9, adjust=False, min_periods=1).mean()
    d['MACD_H'] = d['MACD'] - d['MACD_Sig']
    bm = c.rolling(20, min_periods=1).mean()
    bs = c.rolling(20, min_periods=1).std()
    d['BB_U'], d['BB_M'], d['BB_L'] = bm + 2*bs, bm, bm - 2*bs
    bb_range = d['BB_U'] - d['BB_L']
    d['BB_P'] = np.where(bb_range != 0, (c - d['BB_L']) / bb_range, 0.5)
    l14 = l.rolling(14, min_periods=1).min()
    h14 = h.rolling(14, min_periods=1).max()
    stoch_range = h14 - l14
    d['SK'] = np.where(stoch_range != 0, 100*(c-l14)/stoch_range, 50)
    d['SD'] = pd.Series(d['SK'], index=d.index).rolling(3, min_periods=1).mean()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d['ATR'] = tr.rolling(14, min_periods=1).mean()
    d['OBV'] = (np.sign(c.diff()) * v).fillna(0).cumsum()
    tp = (h + l + c) / 3
    cumsum_vol = v.cumsum().replace(0, np.nan)
    d['VWAP'] = (tp * v).cumsum() / cumsum_vol
    plus_dm = h.diff().clip(lower=0)
    minus_dm = (-l.diff()).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)
    atr14 = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    atr14_safe = atr14.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr14_safe
    minus_di = 100 * minus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr14_safe
    di_sum = plus_di + minus_di
    dx = np.where(di_sum != 0, 100*(plus_di-minus_di).abs()/di_sum, 0)
    d['ADX'] = pd.Series(dx, index=d.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d['PDI'], d['MDI'] = plus_di, minus_di
    d['SAR'] = c.rolling(5, min_periods=1).min()
    high9 = h.rolling(9, min_periods=1).max(); low9 = l.rolling(9, min_periods=1).min()
    d['Tenkan'] = (high9 + low9) / 2
    high26 = h.rolling(26, min_periods=1).max(); low26 = l.rolling(26, min_periods=1).min()
    d['Kijun'] = (high26 + low26) / 2
    d['Senkou_A'] = ((d['Tenkan'] + d['Kijun']) / 2).shift(26)
    high52 = h.rolling(52, min_periods=1).max(); low52 = l.rolling(52, min_periods=1).min()
    d['Senkou_B'] = ((high52 + low52) / 2).shift(26)
    d['Chikou'] = c.shift(-26)
    d['Alligator_Jaw'] = c.shift(8).rolling(13, min_periods=1).mean()
    d['Alligator_Teeth'] = c.shift(5).rolling(8, min_periods=1).mean()
    d['Alligator_Lips'] = c.shift(3).rolling(5, min_periods=1).mean()
    d['Volume_Up'] = np.where(c > c.shift(1), v, 0)
    d['Volume_Down'] = np.where(c < c.shift(1), v, 0)
    d['Bull_Volume'] = pd.Series(d['Volume_Up'], index=d.index).rolling(20, min_periods=1).sum()
    d['Bear_Volume'] = pd.Series(d['Volume_Down'], index=d.index).rolling(20, min_periods=1).sum()
    tp_cci = (h + l + c) / 3
    tp_mean = tp_cci.rolling(20, min_periods=1).mean()
    tp_mad = tp_cci.rolling(20, min_periods=1).apply(lambda x: np.mean(np.abs(x-x.mean())), raw=True)
    d['CCI'] = np.where(tp_mad != 0, (tp_cci - tp_mean)/(0.015*tp_mad), 0)
    h14w = h.rolling(14, min_periods=1).max(); l14w = l.rolling(14, min_periods=1).min()
    wr_range = h14w - l14w
    d['WILLR'] = np.where(wr_range != 0, -100*(h14w-c)/wr_range, -50)
    d['ROC12'] = c.pct_change(12) * 100
    return d


def compute_performance(df, df2):
    c, c2 = df['Close'], df2['Close']
    last = float(c.iloc[-1])
    pers = {}
    for days, label in [(2,'1 Day'),(5,'1 Week'),(22,'1 Month'),(66,'3 Months'),(132,'6 Months')]:
        if len(c) >= days:
            pers[label] = (last / float(c.iloc[-days]) - 1) * 100
    if len(c2) >= 252:
        pers['1 Year'] = (last / float(c2.iloc[-252]) - 1) * 100
    year_start = pd.Timestamp(f'{datetime.now().year}-01-01')
    if c.index.tz is not None:
        year_start = year_start.tz_localize(c.index.tz)
    ytd = c[c.index >= year_start]
    if len(ytd) >= 2:
        pers['YTD'] = (last / float(ytd.iloc[0]) - 1) * 100
    dr = c.pct_change().dropna()
    if len(dr) == 0:
        risk = {k: '-' for k in ['Daily Volatility','Annual Volatility','Sharpe Ratio','Sortino Ratio','Max Drawdown','Avg Daily Return','Best Day','Worst Day']}
        dd = pd.Series([0], index=c.index[-1:])
        return pers, risk, dd
    ann_vol = dr.std() * np.sqrt(252)
    ann_ret = dr.mean() * 252
    risk = {
        'Daily Volatility': f'{dr.std()*100:.2f}%',
        'Annual Volatility': f'{ann_vol*100:.2f}%',
        'Sharpe Ratio': f'{ann_ret/ann_vol:.2f}' if ann_vol > 0 else '-',
    }
    neg = dr[dr < 0]
    dv = neg.std() * np.sqrt(252) if len(neg) > 0 else 0
    risk['Sortino Ratio'] = f'{ann_ret/dv:.2f}' if dv > 0 else '-'
    cum = (1 + dr).cumprod()
    pk = cum.cummax()
    dd = (cum - pk) / pk
    risk.update({'Max Drawdown': f'{dd.min()*100:.2f}%', 'Avg Daily Return': f'{dr.mean()*100:.4f}%', 'Best Day': f'{dr.max()*100:.2f}%', 'Worst Day': f'{dr.min()*100:.2f}%'})
    return pers, risk, dd


def compute_score_criteria(d, lang='ar'):
    last = d.iloc[-1]
    c = float(last['Close'])
    criteria = {}
    score = 0
    labels = TRANSLATIONS['score_criteria'][lang]

    ema7   = float(last['EMA7'])   if pd.notna(last['EMA7'])   else 0
    ema20  = float(last['EMA20'])  if pd.notna(last['EMA20'])  else 0
    ema50  = float(last['EMA50'])  if pd.notna(last['EMA50'])  else 0
    ema200 = float(last['EMA200']) if pd.notna(last['EMA200']) else 0

    checks = [
        (labels['1'],  pd.notna(last['EMA7'])   and c > float(last['EMA7'])),
        (labels['2'],  pd.notna(last['EMA20'])  and c > float(last['EMA20'])),
        (labels['3'],  pd.notna(last['EMA50'])  and c > float(last['EMA50'])),
        (labels['4'],  pd.notna(last['EMA200']) and c > float(last['EMA200'])),
        (labels['5'],  pd.notna(last['EMA50'])  and pd.notna(last['EMA200']) and float(last['EMA50']) > float(last['EMA200'])),
        (labels['6'],  ema7 > ema20 > ema50 > ema200),
        (labels['7'],  pd.notna(last['MACD'])   and pd.notna(last['MACD_Sig']) and float(last['MACD']) > float(last['MACD_Sig'])),
        (labels['8'],  pd.notna(last['MACD_H']) and float(last['MACD_H']) > 0),
        (labels['9'],  pd.notna(last['RSI'])    and float(last['RSI']) > 50),
        (labels['10'], pd.notna(last['ROC12'])  and float(last['ROC12']) > 0),
        (labels['11'], pd.notna(last['ADX'])    and float(last['ADX']) > 25),
        (labels['12'], pd.notna(last['PDI'])    and pd.notna(last['MDI']) and float(last['PDI']) > float(last['MDI'])),
    ]

    if len(d) >= 5:
        obv_curr = float(last['OBV']) if pd.notna(last['OBV']) else 0
        obv_prev = float(d.iloc[-5]['OBV']) if pd.notna(d.iloc[-5]['OBV']) else 0
        checks.append((labels['13'], obv_curr > obv_prev))
    else:
        checks.append((labels['13'], False))

    checks.append((labels['14'], pd.notna(last['Bull_Volume']) and pd.notna(last['Bear_Volume']) and float(last['Bull_Volume']) > float(last['Bear_Volume'])))

    sa = float(last['Senkou_A']) if pd.notna(last['Senkou_A']) else 0
    sb = float(last['Senkou_B']) if pd.notna(last['Senkou_B']) else 0
    kumo_top = max(sa, sb)
    checks += [
        (labels['15'], c > kumo_top and kumo_top > 0),
        (labels['16'], pd.notna(last['Tenkan']) and pd.notna(last['Kijun']) and float(last['Tenkan']) > float(last['Kijun'])),
        (labels['17'], pd.notna(last['SAR'])    and c > float(last['SAR'])),
    ]

    jaw   = float(last['Alligator_Jaw'])   if pd.notna(last['Alligator_Jaw'])   else 0
    teeth = float(last['Alligator_Teeth']) if pd.notna(last['Alligator_Teeth']) else 0
    lips  = float(last['Alligator_Lips'])  if pd.notna(last['Alligator_Lips'])  else 0
    checks.append((labels['18'], c > max(jaw, teeth, lips) and max(jaw, teeth, lips) > 0))
    checks.append((labels['19'], pd.notna(last['BB_M']) and c > float(last['BB_M'])))

    if len(d) >= 5:
        week_high = d['High'].iloc[-6:-1].max()
        checks.append((labels['20'], c > float(week_high)))
    else:
        checks.append((labels['20'], False))

    for lbl, cond in checks:
        if cond:
            criteria[lbl] = ('✓', 1); score += 1
        else:
            criteria[lbl] = ('✗', 0)

    return criteria, score

def gen_signals(d, lang='ar'):
    sig  = {}
    last = d.iloc[-1]
    c    = float(last['Close'])
    sl   = TRANSLATIONS['signal_labels'][lang]
    sv   = TRANSLATIONS['signal_values'][lang]

    for col, key in [('SMA20','sma20'), ('SMA50','sma50'), ('SMA200','sma200')]:
        v = float(last[col]) if pd.notna(last[col]) else None
        if v is not None:
            sig[sl[key]] = (sv['bullish'], 1) if c > v else (sv['bearish'], -1)

    for col, key in [('EMA20','ema20'), ('EMA50','ema50'), ('EMA200','ema200')]:
        v = float(last[col]) if pd.notna(last[col]) else None
        if v is not None:
            sig[sl[key]] = (sv['bullish'], 1) if c > v else (sv['bearish'], -1)

    sma50  = float(last['SMA50'])  if pd.notna(last['SMA50'])  else None
    sma200 = float(last['SMA200']) if pd.notna(last['SMA200']) else None
    if sma50 and sma200:
        sig[sl['sma_cross']] = (sv['golden_cross'], 1) if sma50 > sma200 else (sv['death_cross'], -1)

    ema50  = float(last['EMA50'])  if pd.notna(last['EMA50'])  else None
    ema200 = float(last['EMA200']) if pd.notna(last['EMA200']) else None
    if ema50 and ema200:
        sig[sl['ema_cross']] = (sv['golden_cross'], 1) if ema50 > ema200 else (sv['death_cross'], -1)

    rsi = float(last['RSI']) if pd.notna(last['RSI']) else None
    if rsi is not None:
        if rsi > 70:
            sig[sl['rsi']] = (sv['rsi_overbought'].format(v=rsi), -1)
        elif rsi < 30:
            sig[sl['rsi']] = (sv['rsi_oversold'].format(v=rsi), 1)
        else:
            sig[sl['rsi']] = (sv['rsi_neutral'].format(v=rsi), 0)

    mh = float(last['MACD_H']) if pd.notna(last['MACD_H']) else None
    if mh is not None:
        sig[sl['macd']] = (sv['bullish'], 1) if mh > 0 else (sv['bearish'], -1)

    roc12 = float(last['ROC12']) if pd.notna(last['ROC12']) else None
    if roc12 is not None:
        if roc12 > 5:
            sig[sl['roc12']] = (sv['roc_strong_up'].format(v=roc12), 1)
        elif roc12 > 0:
            sig[sl['roc12']] = (sv['roc_up'].format(v=roc12), 1)
        elif roc12 > -5:
            sig[sl['roc12']] = (sv['roc_down'].format(v=roc12), -1)
        else:
            sig[sl['roc12']] = (sv['roc_strong_down'].format(v=roc12), -1)

    adx   = float(last['ADX']) if pd.notna(last['ADX']) else None
    pdi   = float(last['PDI']) if pd.notna(last['PDI']) else None
    mdi_v = float(last['MDI']) if pd.notna(last['MDI']) else None
    if all(x is not None for x in [adx, pdi, mdi_v]):
        if pdi > mdi_v:
            key = 'adx_strong_up' if adx > 25 else 'adx_weak_up'
            sig[sl['adx']] = (sv[key].format(v=adx), 1 if adx > 25 else 0)
        else:
            key = 'adx_strong_down' if adx > 25 else 'adx_weak_down'
            sig[sl['adx']] = (sv[key].format(v=adx), -1 if adx > 25 else 0)

    vavg = d['Volume'].rolling(20, min_periods=1).mean().iloc[-1]
    vnow = float(last['Volume'])
    if pd.notna(vavg) and vavg > 0:
        vr = vnow / vavg
        if vr > 1.5:
            vtxt = sv['vol_high'].format(r=vr)
        elif vr < 0.5:
            vtxt = sv['vol_low'].format(r=vr)
        else:
            vtxt = sv['vol_normal'].format(r=vr)
        sig[sl['volume']] = (vtxt, 0)

    signal_score = sum(val[1] for val in sig.values())
    return sig, signal_score

def recommendation(score, lang='ar'):
    rec = TRANSLATIONS['recommendation'][lang]
    if score >= 16:   return rec['strong_positive'], GREEN_HEX
    elif score >= 12: return rec['positive'],        '#66BB6A'
    elif score <= 4:  return rec['strong_negative'], RED_HEX
    elif score <= 8:  return rec['negative'],        '#EF5350'
    return rec['neutral'], ORANGE_HEX


def decision_text(v, lang='ar'):
    dec = TRANSLATIONS['decision'][lang]
    return dec['pos'] if v > 0 else (dec['neg'] if v < 0 else dec['neu'])

# ################الشموع############################
#YASIR
# ################الشموع محدثة############################
def detect_candle_patterns(df):
    patterns = []
    if len(df) < 4:
        return patterns

    o = df['Open'].values.astype(float)
    h = df['High'].values.astype(float)
    l = df['Low'].values.astype(float)
    c = df['Close'].values.astype(float)
    dates = df.index

    def body(i):
        return abs(c[i] - o[i])

    def candle(i):
        return h[i] - l[i]

    def upper_shadow(i):
        return h[i] - max(c[i], o[i])

    def lower_shadow(i):
        return min(c[i], o[i]) - l[i]

    def is_bull(i):
        return c[i] > o[i]

    def is_bear(i):
        return c[i] < o[i]

    def mid_body(i):
        return (o[i] + c[i]) / 2.0

    def body_top(i):
        return max(o[i], c[i])

    def body_bot(i):
        return min(o[i], c[i])

    def is_small_body(i, avg):
        return body(i) < avg * 0.3

    def is_large_body(i, avg):
        return body(i) > avg * 0.8

    def in_downtrend(i, lookback=5):
        start = max(0, i - lookback)
        return c[i] < c[start] and sum(1 for j in range(start, i) if c[j] < o[j]) >= lookback * 0.6

    def in_uptrend(i, lookback=5):
        start = max(0, i - lookback)
        return c[i] > c[start] and sum(1 for j in range(start, i) if c[j] > o[j]) >= lookback * 0.6

    for i in range(2, len(df)):
        avg_body = np.mean([body(j) for j in range(max(0, i - 10), i)]) or 1e-9
        date_lbl = dates[i].strftime('%Y-%m-%d')
        cr = candle(i)

        # SINGLE CANDLE -------------------------------------------------
        if body(i) < 0.05 * cr and cr > 0:
            if lower_shadow(i) > 2 * body(i) and upper_shadow(i) < cr * 0.1:
                patterns.append((date_lbl, 'دوجي اليعسوب', 'Dragonfly Doji', True))
                continue
            if upper_shadow(i) > 2 * body(i) and lower_shadow(i) < cr * 0.1:
                patterns.append((date_lbl, 'دوجي شاهد القبر', 'Gravestone Doji', False))
                continue
            if upper_shadow(i) > cr * 0.3 and lower_shadow(i) > cr * 0.3:
                patterns.append((date_lbl, 'دوجي طويل الأرجل', 'Long-Legged Doji', None))
                continue
            patterns.append((date_lbl, 'دوجي', 'Doji', None))
            continue

        if (lower_shadow(i) > 2 * body(i) and
                upper_shadow(i) < 0.3 * body(i) and body(i) > 0):
            if in_downtrend(i):
                patterns.append((date_lbl, 'المطرقة', 'Hammer', True))
            else:
                patterns.append((date_lbl, 'المشنقة', 'Hanging Man', False))
            continue

        if (upper_shadow(i) > 2 * body(i) and
                lower_shadow(i) < 0.3 * body(i) and body(i) > 0):
            if in_downtrend(i):
                patterns.append((date_lbl, 'المطرقة المقلوبة', 'Inverted Hammer', True))
            else:
                patterns.append((date_lbl, 'النجمة الساقطة', 'Shooting Star', False))
            continue

        if (upper_shadow(i) < body(i) * 0.05 and
                lower_shadow(i) < body(i) * 0.05 and
                is_large_body(i, avg_body)):
            if is_bull(i):
                patterns.append((date_lbl, 'ماروبوزو صاعد', 'Bullish Marubozu', True))
            else:
                patterns.append((date_lbl, 'ماروبوزو هابط', 'Bearish Marubozu', False))
            continue

        if (is_small_body(i, avg_body) and
                upper_shadow(i) > body(i) and
                lower_shadow(i) > body(i) and
                cr > avg_body * 0.5):
            patterns.append((date_lbl, 'القمة الدوارة', 'Spinning Top', None))
            continue

        # TWO CANDLES ---------------------------------------------------
        if (is_bear(i - 1) and is_bull(i) and
                o[i] <= c[i - 1] and c[i] >= o[i - 1] and
                body(i) > body(i - 1)):
            patterns.append((date_lbl, 'الابتلاع الصعودي', 'Bullish Engulfing', True))
            continue

        if (is_bull(i - 1) and is_bear(i) and
                o[i] >= c[i - 1] and c[i] <= o[i - 1] and
                body(i) > body(i - 1)):
            patterns.append((date_lbl, 'الابتلاع الهبوطي', 'Bearish Engulfing', False))
            continue

        if (is_bear(i - 1) and is_bull(i) and
                is_large_body(i - 1, avg_body) and
                body_top(i) < body_top(i - 1) and
                body_bot(i) > body_bot(i - 1)):
            patterns.append((date_lbl, 'الحرامي الصعودي', 'Bullish Harami', True))
            continue

        if (is_bull(i - 1) and is_bear(i) and
                is_large_body(i - 1, avg_body) and
                body_top(i) < body_top(i - 1) and
                body_bot(i) > body_bot(i - 1)):
            patterns.append((date_lbl, 'الحرامي الهبوطي', 'Bearish Harami', False))
            continue

        if (is_bear(i - 1) and is_bull(i) and
                abs(l[i] - l[i - 1]) < avg_body * 0.1 and
                in_downtrend(i)):
            patterns.append((date_lbl, 'قاع الملقط', 'Tweezer Bottom', True))
            continue

        if (is_bull(i - 1) and is_bear(i) and
                abs(h[i] - h[i - 1]) < avg_body * 0.1 and
                in_uptrend(i)):
            patterns.append((date_lbl, 'قمة الملقط', 'Tweezer Top', False))
            continue

        if (is_bear(i - 1) and is_bull(i) and
                o[i] < l[i - 1] and
                c[i] > mid_body(i - 1) and c[i] < o[i - 1]):
            patterns.append((date_lbl, 'خط الاختراق', 'Piercing Line', True))
            continue

        if (is_bull(i - 1) and is_bear(i) and
                o[i] > h[i - 1] and
                c[i] < mid_body(i - 1) and c[i] > o[i - 1]):
            patterns.append((date_lbl, 'الغطاء السحابي', 'Dark Cloud Cover', False))
            continue

        if (is_bear(i - 1) and is_bull(i) and
                is_large_body(i - 1, avg_body) and
                o[i] < c[i - 1] and
                abs(c[i] - c[i - 1]) < avg_body * 0.1):
            patterns.append((date_lbl, 'على العنق', 'On-Neck', False))
            continue

        # THREE+ CANDLES -----------------------------------------------
        if i >= 2:
            if (is_bear(i - 2) and
                    is_small_body(i - 1, avg_body) and
                    is_bull(i) and
                    c[i] > mid_body(i - 2) and
                    body_top(i - 1) < body_bot(i - 2)):
                patterns.append((date_lbl, 'نجمة الصباح', 'Morning Star', True))
                continue

            if (is_bull(i - 2) and
                    is_small_body(i - 1, avg_body) and
                    is_bear(i) and
                    c[i] < mid_body(i - 2) and
                    body_bot(i - 1) > body_top(i - 2)):
                patterns.append((date_lbl, 'نجمة المساء', 'Evening Star', False))
                continue

            if (is_bear(i - 2) and
                    body(i - 1) < 0.05 * candle(i - 1) and candle(i - 1) > 0 and
                    is_bull(i) and
                    c[i] > mid_body(i - 2)):
                patterns.append((date_lbl, 'نجمة الصباح دوجي', 'Morning Doji Star', True))
                continue

            if (is_bull(i - 2) and
                    body(i - 1) < 0.05 * candle(i - 1) and candle(i - 1) > 0 and
                    is_bear(i) and
                    c[i] < mid_body(i - 2)):
                patterns.append((date_lbl, 'نجمة المساء دوجي', 'Evening Doji Star', False))
                continue

            if (all(c[j] > o[j] for j in [i - 2, i - 1, i]) and
                    c[i - 1] > c[i - 2] and c[i] > c[i - 1] and
                    all(is_large_body(j, avg_body) for j in [i - 2, i - 1, i]) and
                    o[i - 1] > o[i - 2] and o[i] > o[i - 1]):
                patterns.append((date_lbl, 'ثلاثة جنود بيض', 'Three White Soldiers', True))
                continue

            if (all(c[j] < o[j] for j in [i - 2, i - 1, i]) and
                    c[i - 1] < c[i - 2] and c[i] < c[i - 1] and
                    all(is_large_body(j, avg_body) for j in [i - 2, i - 1, i]) and
                    o[i - 1] < o[i - 2] and o[i] < o[i - 1]):
                patterns.append((date_lbl, 'ثلاثة غربان سوداء', 'Three Black Crows', False))
                continue

            if (is_bear(i - 2) and is_bull(i - 1) and is_bull(i) and
                    body_top(i - 1) < body_top(i - 2) and
                    body_bot(i - 1) > body_bot(i - 2) and
                    c[i] > body_top(i - 2)):
                patterns.append((date_lbl, 'ثلاثة من الداخل صاعد', 'Three Inside Up', True))
                continue

            if (is_bull(i - 2) and is_bear(i - 1) and is_bear(i) and
                    body_top(i - 1) < body_top(i - 2) and
                    body_bot(i - 1) > body_bot(i - 2) and
                    c[i] < body_bot(i - 2)):
                patterns.append((date_lbl, 'ثلاثة من الداخل هابط', 'Three Inside Down', False))
                continue

            if (is_bear(i - 2) and is_bull(i - 1) and is_bull(i) and
                    body(i - 1) > body(i - 2) and
                    o[i - 1] <= c[i - 2] and c[i - 1] >= o[i - 2] and
                    c[i] > c[i - 1]):
                patterns.append((date_lbl, 'ثلاثة من الخارج صاعد', 'Three Outside Up', True))
                continue

            if (is_bull(i - 2) and is_bear(i - 1) and is_bear(i) and
                    body(i - 1) > body(i - 2) and
                    o[i - 1] >= c[i - 2] and c[i - 1] <= o[i - 2] and
                    c[i] < c[i - 1]):
                patterns.append((date_lbl, 'ثلاثة من الخارج هابط', 'Three Outside Down', False))
                continue

            if (is_bear(i - 2) and
                    body(i - 1) < 0.05 * candle(i - 1) and candle(i - 1) > 0 and
                    is_bull(i) and
                    h[i - 1] < l[i - 2] and h[i - 1] < l[i]):
                patterns.append((date_lbl, 'الطفل المتروك صاعد', 'Abandoned Baby Bull', True))
                continue

            if (is_bull(i - 2) and
                    body(i - 1) < 0.05 * candle(i - 1) and candle(i - 1) > 0 and
                    is_bear(i) and
                    l[i - 1] > h[i - 2] and l[i - 1] > h[i]):
                patterns.append((date_lbl, 'الطفل المتروك هابط', 'Abandoned Baby Bear', False))
                continue

            if i >= 4:
                if (is_bull(i - 4) and is_large_body(i - 4, avg_body) and
                        all(c[j] < o[j] and body(j) < body(i - 4) for j in [i - 3, i - 2, i - 1]) and
                        all(l[j] > l[i - 4] for j in [i - 3, i - 2, i - 1]) and
                        is_bull(i) and c[i] > c[i - 4] and is_large_body(i, avg_body)):
                    patterns.append((date_lbl, 'ثلاث طرق صاعدة', 'Rising Three Methods', True))
                    continue

                if (is_bear(i - 4) and is_large_body(i - 4, avg_body) and
                        all(c[j] > o[j] and body(j) < body(i - 4) for j in [i - 3, i - 2, i - 1]) and
                        all(h[j] < h[i - 4] for j in [i - 3, i - 2, i - 1]) and
                        is_bear(i) and c[i] < c[i - 4] and is_large_body(i, avg_body)):
                    patterns.append((date_lbl, 'ثلاث طرق هابطة', 'Falling Three Methods', False))
                    continue

    seen = set()
    unique = []
    for p in reversed(patterns):
        if p[2] not in seen:
            seen.add(p[2])
            unique.append(p)
        if len(unique) == 8:
            break
    return list(reversed(unique))


# ---------------------------------------------------------------------
# CHART WITH GUARANTEED NON‑CROSSING CONNECTORS (Final Corrected Version)
# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# CHART WITH GUARANTEED NON‑CROSSING SMOOTH CONNECTORS
# ---------------------------------------------------------------------
def make_candle_pattern_chart(df, patterns):
    """
    Generates a candlestick chart with pattern annotations using
    SMOOTH BÉZIER CURVES routed through side lanes — guaranteed
    non-crossing, non-overlapping labels, and minimal candle overlap.
    """
    from matplotlib.path import Path
    import matplotlib.patches as mpatches

    # ── Data prep ────────────────────────────────────────────────────
    df = df.tail(60).copy()
    df_plot = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

    mc = mpf.make_marketcolors(
        up='#26a69a', down='#ef5350', edge='inherit',
        wick='inherit', volume={'up': '#80cbc4', 'down': '#ef9a9a'}
    )
    st = mpf.make_mpf_style(
        marketcolors=mc, gridstyle=':', gridcolor='#dddddd',
        rc={'axes.facecolor': '#FAFAFA'}
    )

    fig, axlist = mpf.plot(
        df_plot, type='candle', style=st, volume=False,
        figsize=(16, 7), returnfig=True, warn_too_much_data=10_000
    )
    ax = axlist[0]
    date_to_pos = {pd.Timestamp(d).date(): i for i, d in enumerate(df.index)}

    # ── Resolve patterns to x/y positions ────────────────────────────
    resolved = []
    for date_lbl, ar_name, en_name, bullish in patterns:
        pos = date_to_pos.get(pd.to_datetime(date_lbl).date())
        if pos is None:
            continue
        row = df.iloc[pos]
        # Bullish / neutral → connect at High  |  Bearish → connect at Low
        conn_y = float(row['High']) if (bullish is True or bullish is None) \
                 else float(row['Low'])
        resolved.append(dict(
            pos=float(pos),
            high=float(row['High']),
            low=float(row['Low']),
            conn_y=conn_y,
            name=ar_name,
            bullish=bullish,
        ))

    if not resolved:
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    # ── Chart geometry ───────────────────────────────────────────────
    ylo, yhi = ax.get_ylim()
    xlo, xhi = ax.get_xlim()
    xspan = xhi - xlo
    yspan = yhi - ylo
    xmid  = (xlo + xhi) / 2.0

    # ── Split annotations into LEFT side / RIGHT side ────────────────
    #    based on whether the candle sits in the left or right half
    left_anns  = [a for a in resolved if a['pos'] <  xmid]
    right_anns = [a for a in resolved if a['pos'] >= xmid]

    # Balance: if one side is completely empty, donate one item
    if not left_anns and len(right_anns) > 1:
        right_anns.sort(key=lambda a: a['pos'])
        left_anns.append(right_anns.pop(0))
    elif not right_anns and len(left_anns) > 1:
        left_anns.sort(key=lambda a: a['pos'], reverse=True)
        right_anns.append(left_anns.pop(0))

    # ══════════════════════════════════════════════════════════════════
    # CRITICAL — sort each side by conn_y DESCENDING.
    # The label slots are also allocated top-to-bottom.
    # Because both sequences share the same vertical order,
    # smooth outward-curving paths are GUARANTEED never to cross.
    # ══════════════════════════════════════════════════════════════════
    left_anns.sort(key=lambda  a: a['conn_y'], reverse=True)
    right_anns.sort(key=lambda a: a['conn_y'], reverse=True)

    # ── Label X-positions (columns in the margins) ───────────────────
    L_LABEL_X = xlo - xspan * 0.22          # left  label column
    R_LABEL_X = xhi + xspan * 0.22          # right label column

    # ── Bézier routing lanes — just outside the candle area ──────────
    #    Curves are "attracted" here so they bypass the candles.
    L_LANE_X = xlo - xspan * 0.06
    R_LANE_X = xhi + xspan * 0.06

    # ── Vertical label slots (evenly spaced, never overlap) ──────────
    v_pad = yspan * 0.05
    y_top = yhi + v_pad                     # topmost label centre
    y_bot = ylo - v_pad                     # bottommost label centre

    def _vslots(n):
        """Return *n* evenly-spaced Y values from y_top → y_bot."""
        if n == 0:
            return []
        if n == 1:
            return [(y_top + y_bot) / 2.0]
        return np.linspace(y_top, y_bot, n).tolist()

    l_ys = _vslots(len(left_anns))
    r_ys = _vslots(len(right_anns))

    # ── Drawing helper ───────────────────────────────────────────────
    def _draw(ann, label_x, label_y, side):
        """
        Draw ONE connector + label.

        Path (cubic Bézier with 4 vertices):
            P0  = candle tip   (pos, conn_y)
            P1  = routing lane (lane_x, conn_y)   ← same height as candle
            P2  = routing lane (lane_x, label_y)   ← same height as label
            P3  = label edge   (end_x,  label_y)

        Because P1 and P2 share the lane's X-coordinate, the curve
        swings outward to the margin, keeps clear of the candle zone,
        and arrives at the label horizontally — exactly like the
        reference image.
        """
        px    = ann['pos']
        cy    = ann['conn_y']
        name  = ann['name']
        bull  = ann['bullish']

        # Colour palette
        color = ('#1B5E20' if bull is True
                 else '#B71C1C' if bull is False
                 else '#E65100')

        # Side-dependent constants
        if side == 'left':
            ha     = 'right'
            lane_x = L_LANE_X
            end_x  = label_x + xspan * 0.02      # small gap before box
        else:
            ha     = 'left'
            lane_x = R_LANE_X
            end_x  = label_x - xspan * 0.02

        # ── Cubic Bézier ──
        verts = [
            (px,     cy),          # P0 — candle tip
            (lane_x, cy),          # P1 — pull toward lane at candle height
            (lane_x, label_y),     # P2 — pull toward lane at label height
            (end_x,  label_y),     # P3 — arrive at label horizontally
        ]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]

        patch = mpatches.PathPatch(
            Path(verts, codes),
            facecolor='none',
            edgecolor=color,
            linewidth=1.4,
            clip_on=False,
            zorder=5,
            alpha=0.82,
        )
        ax.add_patch(patch)

        # ── Small dot on the candle ──
        ax.plot(
            px, cy, 'o',
            color=color,
            markersize=5,
            clip_on=False,
            zorder=6,
            markeredgecolor='white',
            markeredgewidth=0.5,
        )

        # ── Label text box ──
        ax.text(
            label_x, label_y, name,
            fontsize=9,
            color=color,
            ha=ha,
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.4',
                facecolor='white',
                edgecolor=color,
                alpha=0.95,
                linewidth=1.0,
            ),
            clip_on=False,
            zorder=10,
        )

    # ── Render every connector ───────────────────────────────────────
    for ann, y in zip(left_anns,  l_ys):
        _draw(ann, L_LABEL_X, y, side='left')
    for ann, y in zip(right_anns, r_ys):
        _draw(ann, R_LABEL_X, y, side='right')

    # ── Expand axis limits so labels + curves are fully visible ──────
    ax.set_xlim(L_LABEL_X - xspan * 0.10, R_LABEL_X + xspan * 0.10)
    ax.set_ylim(y_bot - yspan * 0.12,     y_top + yspan * 0.12)

    fig.tight_layout(rect=[0.04, 0.04, 0.96, 0.96])

    # ── Return PNG bytes ─────────────────────────────────────────────
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()



###################################نهاية الشموع
def detect_divergences(d):
    divergences = []
    df = d.tail(60).copy()
    if len(df) < 20: return divergences
    c = df['Close'].values; rsi = df['RSI'].values; mcd = df['MACD'].values
    def find_local_min_idx(arr, n=5):
        return [i for i in range(n, len(arr)-n) if arr[i] == min(arr[i-n:i+n+1])]
    def find_local_max_idx(arr, n=5):
        return [i for i in range(n, len(arr)-n) if arr[i] == max(arr[i-n:i+n+1])]
    if not (np.all(np.isnan(rsi)) or np.sum(~np.isnan(rsi)) < 15):
        price_lows = find_local_min_idx(c); rsi_lows = find_local_min_idx(rsi)
        price_highs = find_local_max_idx(c); rsi_highs = find_local_max_idx(rsi)
        if len(price_lows)>=2 and len(rsi_lows)>=2:
            p1,p2 = price_lows[-2],price_lows[-1]; r1,r2 = rsi_lows[-2],rsi_lows[-1]
            if c[p2]<c[p1] and rsi[r2]>rsi[r1]:
                divergences.append(('RSI','تباعد إيجابي (صعودي)','Bullish Divergence'))
        if len(price_highs)>=2 and len(rsi_highs)>=2:
            p1,p2 = price_highs[-2],price_highs[-1]; r1,r2 = rsi_highs[-2],rsi_highs[-1]
            if c[p2]>c[p1] and rsi[r2]<rsi[r1]:
                divergences.append(('RSI','تباعد سلبي (هبوطي)','Bearish Divergence'))
    if not (np.all(np.isnan(mcd)) or np.sum(~np.isnan(mcd)) < 15):
        price_lows2 = find_local_min_idx(c); macd_lows = find_local_min_idx(mcd)
        price_highs2 = find_local_max_idx(c); macd_highs = find_local_max_idx(mcd)
        if len(price_lows2)>=2 and len(macd_lows)>=2:
            p1,p2 = price_lows2[-2],price_lows2[-1]; m1,m2 = macd_lows[-2],macd_lows[-1]
            if c[p2]<c[p1] and mcd[m2]>mcd[m1]:
                divergences.append(('MACD','تباعد إيجابي (صعودي)','Bullish Divergence'))
        if len(price_highs2)>=2 and len(macd_highs)>=2:
            p1,p2 = price_highs2[-2],price_highs2[-1]; m1,m2 = macd_highs[-2],macd_highs[-1]
            if c[p2]>c[p1] and mcd[m2]<mcd[m1]:
                divergences.append(('MACD','تباعد سلبي (هبوطي)','Bearish Divergence'))
    return divergences


def find_sr(df, d_ind=None, n_levels=8):
    h_arr = df['High'].values.astype(float); l_arr = df['Low'].values.astype(float)
    c_arr = df['Close'].values.astype(float); v_arr = df['Volume'].values.astype(float)
    cur = float(c_arr[-1])
    raw_sup = []; raw_res = []
    for order in (3,5,7,10):
        w = 1.0 + order*0.15
        ph = argrelextrema(h_arr, np.greater_equal, order=order)[0]
        pl = argrelextrema(l_arr, np.less_equal, order=order)[0]
        for i in ph: raw_res.append((round(h_arr[i],4), w))
        for i in pl: raw_sup.append((round(l_arr[i],4), w))
    for pct in (0.03,0.05,0.07,0.10):
        pivot_lo = c_arr[0]; pivot_hi = c_arr[0]; direction = None
        for i in range(1, len(c_arr)):
            v = c_arr[i]
            if direction is None:
                if v > pivot_hi*(1+pct): direction='up'; pivot_hi=v
                elif v < pivot_lo*(1-pct): direction='down'; pivot_lo=v
            elif direction=='up':
                if v > pivot_hi: pivot_hi=v
                elif v < pivot_hi*(1-pct): raw_res.append((round(pivot_hi,4),1.8)); direction='down'; pivot_lo=v; pivot_hi=v
            elif direction=='down':
                if v < pivot_lo: pivot_lo=v
                elif v > pivot_lo*(1+pct): raw_sup.append((round(pivot_lo,4),1.8)); direction='up'; pivot_hi=v; pivot_lo=v
    vol_avg = np.mean(v_arr) if len(v_arr) > 0 else 1.0
    for i in range(len(v_arr)):
        if v_arr[i] > 1.5*vol_avg:
            price = round(c_arr[i],4); bar_mid = (h_arr[i]+l_arr[i])/2
            if price >= bar_mid: raw_res.append((price,1.0))
            else:                raw_sup.append((price,1.0))
    if d_ind is not None:
        for ema_col, ema_w in [('EMA20',2.0),('EMA50',2.5),('EMA100',2.5),('EMA200',3.0)]:
            if ema_col in d_ind.columns:
                val = d_ind[ema_col].iloc[-1]
                if pd.notna(val):
                    ev = round(float(val),4)
                    if ev < cur: raw_sup.append((ev,ema_w))
                    elif ev > cur: raw_res.append((ev,ema_w))
    def cluster_score(items):
        if not items: return []
        items_s = sorted(items, key=lambda x: x[0])
        groups = [([items_s[0][0]], [items_s[0][1]])]
        for price, w in items_s[1:]:
            ref = np.mean(groups[-1][0])
            if abs(price-ref)/max(abs(ref),1e-9) <= 0.008:
                groups[-1][0].append(price); groups[-1][1].append(w)
            else:
                groups.append(([price],[w]))
        return [(round(np.mean(gp),2), sum(gw)) for gp,gw in groups]
    sup_scored = cluster_score(raw_sup); res_scored = cluster_score(raw_res)
    sup_below = [(p,s) for p,s in sup_scored if p < cur]
    res_above = [(p,s) for p,s in res_scored if p > cur]
    sup_top = sorted(sup_below, key=lambda x: -x[1])[:n_levels]
    res_top = sorted(res_above, key=lambda x: -x[1])[:n_levels]
    sup_final = sorted([p for p,_ in sup_top], reverse=True)
    res_final = sorted([p for p,_ in res_top])
    return sup_final, res_final


def gen_technical_review(d, sig, score, sup, res, info=None, patterns=None, divergences=None):
    last = d.iloc[-1]
    c_price = float(last['Close'])
    sections = []

    ema7   = float(last['EMA7'])   if pd.notna(last['EMA7'])   else None
    ema20  = float(last['EMA20'])  if pd.notna(last['EMA20'])  else None
    ema50  = float(last['EMA50'])  if pd.notna(last['EMA50'])  else None
    ema200 = float(last['EMA200']) if pd.notna(last['EMA200']) else None
    sma50  = float(last['SMA50'])  if pd.notna(last['SMA50'])  else None
    sma200 = float(last['SMA200']) if pd.notna(last['SMA200']) else None
    adx    = float(last['ADX'])    if pd.notna(last['ADX'])    else None
    pdi    = float(last['PDI'])    if pd.notna(last['PDI'])    else None
    mdi    = float(last['MDI'])    if pd.notna(last['MDI'])    else None

    trend_parts = []
    if all(v is not None for v in [ema7, ema20, ema50, ema200]):
        if ema7 > ema20 > ema50 > ema200:
            trend_parts.append('المتوسطات المتحركة الأسية (7/20/50/200) مرتبة ترتيباً صاعداً مثالياً، مما يدل على اتجاه تصاعدي قوي ومنتظم.')
        elif c_price > ema50 and c_price > ema200:
            trend_parts.append('السعر يتداول فوق المتوسطَين الأسيَين 50 و200، مما يشير إلى استمرار الاتجاه الصعودي على المدى المتوسط والطويل.')
        elif c_price < ema50 and c_price < ema200:
            trend_parts.append('السعر يتداول دون المتوسطَين الأسيَين 50 و200، مما يعكس ضغطاً بيعياً سائداً على المدى المتوسط والطويل.')
        else:
            trend_parts.append('يتباين موقع السعر بالنسبة للمتوسطات المتحركة، مما يشير إلى اتجاه متذبذب يستدعي المراقبة.')
    if sma50 is not None and sma200 is not None:
        if sma50 > sma200:
            trend_parts.append('يُسجَّل تقاطع ذهبي بين المتوسطَين البسيطَين 50 و200، وهو إشارة فنية إيجابية تاريخياً.')
        else:
            trend_parts.append('يُلاحَظ تقاطع سلبي (موت) بين المتوسطَين البسيطَين 50 و200، وهو إشارة تحذيرية للمستثمرين.')
    if adx is not None and pdi is not None and mdi is not None:
        strength  = 'قوي' if adx > 25 else ('معتدل' if adx > 15 else 'ضعيف')
        direction = 'صاعد' if pdi > mdi else 'هابط'
        trend_parts.append(f'يُشير مؤشر ADX إلى اتجاه {direction} {strength} بقيمة {adx:.1f}.')
    sections.append(('الاتجاه العام', ' '.join(trend_parts) if trend_parts else 'لا تتوفر بيانات كافية لتحليل الاتجاه.'))

    rsi      = float(last['RSI'])      if pd.notna(last['RSI'])      else None
    macd     = float(last['MACD'])     if pd.notna(last['MACD'])     else None
    macd_sig = float(last['MACD_Sig']) if pd.notna(last['MACD_Sig']) else None
    macd_h   = float(last['MACD_H'])   if pd.notna(last['MACD_H'])   else None
    roc12    = float(last['ROC12'])    if pd.notna(last['ROC12'])    else None

    mom_parts = []
    if rsi is not None:
        if rsi >= 70:
            mom_parts.append(f'مؤشر القوة النسبية RSI يقرأ {rsi:.1f} في منطقة التشبع الشرائي، مما يستوجب الحذر من تصحيح وشيك.')
        elif rsi <= 30:
            mom_parts.append(f'مؤشر RSI عند {rsi:.1f} في منطقة التشبع البيعي، مما يستدعي مراقبة إشارات الانعكاس المحتملة.')
        elif rsi >= 55:
            mom_parts.append(f'مؤشر RSI عند {rsi:.1f} في المنطقة الإيجابية فوق خط 50، مما يعكس زخماً شرائياً متواصلاً.')
        elif rsi <= 45:
            mom_parts.append(f'مؤشر RSI عند {rsi:.1f} في المنطقة السلبية دون خط 50، مما يعكس ضعفاً في الزخم الشرائي.')
        else:
            mom_parts.append(f'مؤشر RSI محايد عند {rsi:.1f} قريباً من الخط 50.')
    if macd is not None and macd_sig is not None and macd_h is not None:
        if macd > macd_sig and macd_h > 0:
            mom_parts.append('مؤشر الماكد MACD يتداول فوق خط الإشارة مع هستوجرام إيجابي، مما يدعم الزخم الصعودي.')
        elif macd < macd_sig and macd_h < 0:
            mom_parts.append('مؤشر الماكد يتداول دون خط الإشارة مع هستوجرام سلبي، مما يعكس ضعف الزخم الحالي.')
        else:
            mom_parts.append('مؤشر الماكد في مرحلة تقاطع، مما قد يُنذر بتغيير في الاتجاه.')
    if roc12 is not None:
        if roc12 > 5:
            mom_parts.append(f'مؤشر ROC 12 عند {roc12:.2f}% يُشير إلى زخم صاعد قوي على المدى المتوسط.')
        elif roc12 > 0:
            mom_parts.append(f'مؤشر ROC 12 عند {roc12:.2f}% إيجابي، مما يدل على استمرار الزخم الشرائي.')
        elif roc12 > -5:
            mom_parts.append(f'مؤشر ROC 12 عند {roc12:.2f}% سلبي، مما يعكس ضعفاً في الزخم الحالي.')
        else:
            mom_parts.append(f'مؤشر ROC 12 عند {roc12:.2f}% يُشير إلى زخم هبوطي قوي على المدى المتوسط.')
    sections.append(('مؤشرات الزخم', ' '.join(mom_parts) if mom_parts else 'لا تتوفر بيانات كافية.'))

    bb_u = float(last['BB_U']) if pd.notna(last['BB_U']) else None
    bb_m = float(last['BB_M']) if pd.notna(last['BB_M']) else None
    bb_l = float(last['BB_L']) if pd.notna(last['BB_L']) else None
    bb_p = float(last['BB_P']) if pd.notna(last['BB_P']) else None
    atr  = float(last['ATR'])  if pd.notna(last['ATR'])  else None

    vol_parts = []
    if all(v is not None for v in [bb_u, bb_m, bb_l, bb_p]):
        bb_width = (bb_u - bb_l) / bb_m * 100 if bb_m != 0 else 0
        if c_price > bb_u:
            vol_parts.append(f'السعر اخترق الحد العلوي لنطاق بولنجر ({bb_u:.2f})، مما يشير إلى زخم صعودي قوي مع احتمال توقف مؤقت.')
        elif c_price < bb_l:
            vol_parts.append(f'السعر دون الحد السفلي لنطاق بولنجر ({bb_l:.2f})، مما يدل على زخم هبوطي حاد مع احتمال توقف مؤقت.')
        else:
            pos_pct = bb_p * 100
            vol_parts.append(f'السعر داخل نطاق بولنجر عند الموقع {pos_pct:.0f}% بين الحدين، والحد الأوسط عند {bb_m:.2f}.')
        if bb_width < 5:
            vol_parts.append('تضيّق نطاق بولنجر يوحي بتراكم طاقة قد يتبعه تحرك حاد في أحد الاتجاهين.')
        elif bb_width > 20:
            vol_parts.append('اتساع نطاق بولنجر يعكس تذبذباً مرتفعاً في السوق.')
    if atr is not None:
        atr_pct = (atr / c_price) * 100
        if atr_pct > 3:
            vol_parts.append(f'مؤشر ATR يُسجّل {atr:.2f} ({atr_pct:.1f}% من السعر)، مما يُشير إلى تذبذب يومي مرتفع.')
        elif atr_pct < 1:
            vol_parts.append(f'مؤشر ATR عند {atr:.2f} ({atr_pct:.1f}% من السعر)، مما يعكس هدوءاً نسبياً في حركة السعر.')
        else:
            vol_parts.append(f'مؤشر ATR عند {atr:.2f} ({atr_pct:.1f}% من السعر) يُشير إلى تذبذب يومي معتدل.')
    sections.append(('التذبذب ونطاق بولنجر', ' '.join(vol_parts) if vol_parts else 'لا تتوفر بيانات كافية.'))

    obv      = float(last['OBV'])         if pd.notna(last['OBV'])         else None
    bull_vol = float(last['Bull_Volume']) if pd.notna(last['Bull_Volume']) else None
    bear_vol = float(last['Bear_Volume']) if pd.notna(last['Bear_Volume']) else None
    vol_now  = float(last['Volume'])
    vwap     = float(last['VWAP'])        if pd.notna(last['VWAP'])        else None
    vol_avg  = d['Volume'].rolling(20, min_periods=1).mean().iloc[-1]

    volume_parts = []
    if pd.notna(vol_avg) and vol_avg > 0:
        vr = vol_now / vol_avg
        if vr > 1.5:
            volume_parts.append(f'حجم التداول الحالي مرتفع بنسبة {vr:.1f}x فوق متوسط الـ20 يوماً، مما يعكس اهتماماً كبيراً من المشاركين في السوق.')
        elif vr < 0.5:
            volume_parts.append(f'حجم التداول منخفض ({vr:.1f}x من المتوسط)، مما يُشير إلى تراجع في النشاط التداولي وانخفاض الاهتمام.')
        else:
            volume_parts.append(f'حجم التداول طبيعي عند {vr:.1f}x من المتوسط الـ20 يوماً.')
    if bull_vol is not None and bear_vol is not None and (bull_vol + bear_vol) > 0:
        bull_pct = bull_vol / (bull_vol + bear_vol) * 100
        if bull_pct > 55:
            volume_parts.append(f'السيولة الشرائية تهيمن بنسبة {bull_pct:.0f}% من إجمالي الحجم الأخير، مؤشر إيجابي على الطلب الفعّال.')
        elif bull_pct < 45:
            volume_parts.append(f'السيولة على الجانب الهابط تهيمن بنسبة {100-bull_pct:.0f}%، مما يعكس ضغطاً على الورقة المالية.')
        else:
            volume_parts.append(f'توازن نسبي بين السيولة الشرائية ({bull_pct:.0f}%) والبيعية ({100-bull_pct:.0f}%).')
    if vwap is not None:
        if c_price > vwap:
            volume_parts.append(f'مؤشر VWAP يُسجَّل عند {vwap:.2f} والسعر يتداول فوقه، مما يُشير إلى هيمنة المشترين خلال جلسات التداول.')
        else:
            volume_parts.append(f'مؤشر VWAP يُسجَّل عند {vwap:.2f} والسعر يتداول دونه، مما يُشير إلى هيمنة البائعين خلال جلسات التداول.')
    if len(d) >= 5 and obv is not None:
        obv_prev = float(d.iloc[-5]['OBV']) if pd.notna(d.iloc[-5]['OBV']) else None
        if obv_prev is not None:
            if obv > obv_prev:
                volume_parts.append('OBV: المؤشر في اتجاه تصاعدي خلال الأسبوع الأخير، مما يدعم صحة الحركة الصعودية.')
            else:
                volume_parts.append('OBV: المؤشر في اتجاه تراجعي خلال الأسبوع الأخير، مما يُلمح إلى ضعف خفي رغم الحركة السعرية.')
    sections.append(('تحليل الحجم', ' '.join(volume_parts) if volume_parts else 'لا تتوفر بيانات كافية.'))

    tenkan = float(last['Tenkan'])   if pd.notna(last['Tenkan'])   else None
    kijun  = float(last['Kijun'])    if pd.notna(last['Kijun'])    else None
    senk_a = float(last['Senkou_A']) if pd.notna(last['Senkou_A']) else None
    senk_b = float(last['Senkou_B']) if pd.notna(last['Senkou_B']) else None
    sar    = float(last['SAR'])      if pd.notna(last['SAR'])      else None

    adv_parts = []
    if tenkan is not None and kijun is not None:
        if tenkan > kijun:
            adv_parts.append(f'خط التنكن ({tenkan:.2f}) أعلى من خط الكيجن ({kijun:.2f})، إشارة إيجابية في نظام الإيشيموكو.')
        else:
            adv_parts.append(f'خط التنكن ({tenkan:.2f}) أدنى من خط الكيجن ({kijun:.2f})، إشارة سلبية في نظام الإيشيموكو.')
    if senk_a is not None and senk_b is not None:
        kumo_top = max(senk_a, senk_b)
        kumo_bot = min(senk_a, senk_b)
        if c_price > kumo_top:
            adv_parts.append(f'السعر يتداول فوق السحابة السميكة (كوموه) عند {kumo_top:.2f}، مما يُعزز الاتجاه الصعودي.')
        elif c_price < kumo_bot:
            adv_parts.append(f'السعر دون السحابة (كوموه) عند {kumo_bot:.2f}، مما يُعزز الاتجاه الهبوطي.')
        else:
            adv_parts.append('السعر داخل السحابة (كوموه)، مما يدل على مرحلة تردد وعدم حسم في الاتجاه.')
    if sar is not None:
        if c_price > sar:
            adv_parts.append(f'مؤشر بارابوليك SAR عند {sar:.2f} يقع دون السعر الحالي، مما يدعم استمرار الاتجاه الصعودي.')
        else:
            adv_parts.append(f'مؤشر بارابوليك SAR عند {sar:.2f} يعلو السعر الحالي، مما يشير إلى ضعف الزخم الصعودي.')
    sections.append(('مؤشرات متقدمة (إيشيموكو / SAR)', ' '.join(adv_parts) if adv_parts else 'لا تتوفر بيانات كافية.'))

    atr_val = float(last['ATR']) if pd.notna(last['ATR']) else None
    sr_parts = []
    if sup:
        for i, s in enumerate(sup[:5]):
            gap  = abs(c_price - s) / c_price * 100
            side = 'دون' if s < c_price else 'فوق'
            rank = ['الأول', 'الثاني', 'الثالث', 'الرابع', 'الخامس'][i]
            sr_parts.append(f'الدعم {rank}: {s:.2f} ({gap:.1f}% {side} السعر الحالي).')
    if res:
        for i, r in enumerate(res[:5]):
            gap  = abs(r - c_price) / c_price * 100
            side = 'فوق' if r > c_price else 'دون'
            rank = ['الأولى', 'الثانية', 'الثالثة', 'الرابعة', 'الخامسة'][i]
            sr_parts.append(f'المقاومة {rank}: {r:.2f} ({gap:.1f}% {side} السعر الحالي).')
    v_arr   = d['Volume'].values.astype(float)
    vol_avg2 = np.mean(v_arr) if len(v_arr) > 0 else 1
    hv_closes = [float(d.iloc[i]['Close']) for i in np.where(v_arr > 1.5 * vol_avg2)[0]]
    hv_res = sorted([p for p in hv_closes if p > c_price])
    hv_sup = sorted([p for p in hv_closes if p <= c_price], reverse=True)
    if hv_sup:
        sr_parts.append(f'دعم حجمي بارز عند {hv_sup[0]:.2f} — ناتج عن تداولات كثيفة سابقة.')
    if hv_res:
        sr_parts.append(f'مقاومة حجمية بارزة عند {hv_res[0]:.2f} — ناتجة عن تداولات كثيفة سابقة.')
    if atr_val is not None:
        t1_up = c_price + 1.0 * atr_val; t2_up = c_price + 2.0 * atr_val
        t1_dn = c_price - 1.0 * atr_val; t2_dn = c_price - 2.0 * atr_val
        sr_parts.append(f'ATR ({atr_val:.2f}): الأهداف الصعودية {t1_up:.2f} و {t2_up:.2f}. مستويات التوقف {t1_dn:.2f} و {t2_dn:.2f}.')
    nearest_s = sup[0] if sup and sup[0] < c_price else None
    nearest_r = res[0] if res and res[0] > c_price else None
    if nearest_s and nearest_r and (c_price - nearest_s) > 0:
        rr = (nearest_r - c_price) / (c_price - nearest_s)
        sr_parts.append(f'نسبة العائد إلى المخاطرة (R:R): {rr:.1f}x بين أقرب دعم ومقاومة.')
    if not sr_parts:
        sr_parts.append('لم يتم رصد مستويات دعم أو مقاومة واضحة في الفترة المحللة.')
    sections.append(('مستويات الدعم والمقاومة والأهداف السعرية', ' '.join(sr_parts)))

    rec_txt, _ = recommendation(score)
    if score >= 16:
        outlook = (f'الصورة الفنية الشاملة إيجابية بدرجة عالية وفق نتيجة {score}/20، '
                   f'إذ تتوافق معظم المؤشرات التقنية المدروسة مع الاتجاه الصعودي على مختلف الأطر الزمنية. '
                   f'مستويات الدعم والمقاومة المرصودة تمثل نقاط مراقبة فنية مهمة.')
    elif score >= 12:
        outlook = (f'تميل القراءة الفنية الإجمالية بنتيجة {score}/20 نحو الإيجابية، '
                   f'وتدعم غالبية المؤشرات الاتجاه الصعودي مع وجود بعض الإشارات المتحفظة '
                   f'التي تستدعي متابعة مستويات الدعم والمقاومة المذكورة.')
    elif score <= 4:
        outlook = (f'الصورة الفنية الشاملة سلبية وفق نتيجة {score}/20، '
                   f'إذ تُشير معظم المؤشرات التقنية إلى ضغط هبوطي مستمر. '
                   f'مراقبة إشارات الانعكاس عند مستويات الدعم المرصودة أمر جوهري في هذه المرحلة.')
    elif score <= 8:
        outlook = (f'تميل القراءة الفنية بنتيجة {score}/20 نحو السلبية، '
                   f'ويُلاحَظ تراجع ملموس في قوة الاتجاه الصعودي وفق معظم المؤشرات. '
                   f'متابعة الأطر الزمنية المختلفة ومستويات الدعم الرئيسية يساعد في تقييم صحة الاتجاه الحالي.')
    else:
        outlook = (f'تُعطي المؤشرات الفنية مجتمعةً قراءة محايدة بنتيجة {score}/20، '
                   f'ولا يوجد اتجاه صعودي أو هبوطي راسخ في الوقت الراهن. '
                   f'متابعة كسر مستويات الدعم أو المقاومة القريبة سيُحدد مسار الاتجاه القادم.')
    sections.append(('الخلاصة الفنية', outlook))

    if divergences:
        div_parts = [f'{ind}: {ar_type} — يُشير إلى احتمال تغيير في الزخم الحالي.' for ind, ar_type, en_type in divergences]
        sections.append(('التباعد بين السعر والمؤشرات', ' '.join(div_parts)))
    else:
        sections.append(('التباعد بين السعر والمؤشرات',
                          'لا يُلاحَظ تباعد واضح بين السعر ومؤشري RSI وMACD في الفترة الأخيرة، مما يُشير إلى انسجام الزخم مع حركة السعر.'))

    w52_high = info.get('fiftyTwoWeekHigh') if info else None
    w52_low  = info.get('fiftyTwoWeekLow')  if info else None
    if w52_high and w52_low and float(w52_high) != float(w52_low):
        pos_pct   = (c_price - float(w52_low)) / (float(w52_high) - float(w52_low)) * 100
        dist_high = (float(w52_high) - c_price) / c_price * 100
        dist_low  = (c_price - float(w52_low))  / c_price * 100
        sections.append(('الموقع من نطاق 52 أسبوع',
                          f'السعر الحالي يقع عند {pos_pct:.1f}% من النطاق السنوي '
                          f'(أدنى 52 أسبوع: {float(w52_low):.2f} — أعلى 52 أسبوع: {float(w52_high):.2f}). '
                          f'المسافة من القمة: {dist_high:.1f}%. المسافة من القاع: {dist_low:.1f}%.'))

    cci_val   = float(last['CCI'])   if pd.notna(last['CCI'])   else None
    willr     = float(last['WILLR']) if pd.notna(last['WILLR']) else None
    osc_parts = []
    if cci_val is not None:
        if cci_val > 100:
            osc_parts.append(f'CCI: القراءة {cci_val:.0f} فوق مستوى +100 تُشير إلى زخم صعودي قوي مع احتمال تشبع.')
        elif cci_val < -100:
            osc_parts.append(f'CCI: القراءة {cci_val:.0f} دون مستوى -100 تُشير إلى زخم هبوطي مع احتمال تشبع بيعي.')
        else:
            osc_parts.append(f'CCI: القراءة {cci_val:.0f} داخل النطاق المحايد بين -100 و+100.')
    if willr is not None:
        if willr > -20:
            osc_parts.append(f'Williams %R: القراءة {willr:.0f} قريبة من منطقة التشبع الشرائي (فوق -20).')
        elif willr < -80:
            osc_parts.append(f'Williams %R: القراءة {willr:.0f} في منطقة التشبع البيعي (تحت -80).')
        else:
            osc_parts.append(f'Williams %R: القراءة {willr:.0f} في المنطقة المحايدة.')
    if osc_parts:
        sections.append(('مؤشرات CCI وWilliams %R', ' '.join(osc_parts)))

    return sections



#####YASIR3  الدعوم والمقاومات
# # ─────────────────────────────────────────────────────────────
# # 7. CHART FUNCTIONS
# # ─────────────────────────────────────────────────────────────
def _draw_sr_lines(ax, sup, res, xmax, d_ind=None, pivots=None):
    sup_color = '#1565C0'
    res_color = '#B71C1C'
    ema_colors = {
        'EMA20':  ('#2196F3', 'EMA 20'),
        'EMA50':  ('#E53935', 'EMA 50'),
        'EMA100': ('#C620F8', 'EMA 100'),
        'EMA200': ('#000000', 'EMA 200'),
    }

    # ── Draw pivot markers ──
    if pivots:
        for bx, by in pivots.get('highs', []):
            ax.plot(bx, by, 'v', color='#B71C1C', markersize=5,
                    alpha=0.75, zorder=6, markeredgewidth=0)
        for bx, by in pivots.get('lows', []):
            ax.plot(bx, by, '^', color='#1565C0', markersize=5,
                    alpha=0.75, zorder=6, markeredgewidth=0)

    # ── Collect ALL labels ──
    items = []

    if d_ind is not None:
        for col, (clr, lbl) in ema_colors.items():
            if col in d_ind.columns:
                val = d_ind[col].iloc[-1]
                if pd.notna(val):
                    ev = float(val)
                    ax.axhline(ev, color=clr, lw=0.9, ls='-.',
                               alpha=0.55, zorder=8)
                    items.append((ev, lbl, clr, 'white', clr, 6.5))

    for i, s in enumerate(sup):
        ax.axhline(s, color=sup_color, lw=0.7, ls='--',
                   alpha=0.70, zorder=8)
        items.append((s, rtl(f'دعم {i+1}   {s:.2f}'),
                       sup_color, '#E8F4FD', sup_color, 6.5))

    for i, r in enumerate(res):
        ax.axhline(r, color=res_color, lw=0.7, ls='--',
                   alpha=0.70, zorder=8)
        items.append((r, rtl(f'مقاومة {i+1}   {r:.2f}'),
                       res_color, '#FDEDED', res_color, 6.5))

    if not items:
        return

    # ── Sort by price ascending ──
    items.sort(key=lambda x: x[0])
    n = len(items)

    all_prices = [it[0] for it in items]
    price_min = min(all_prices)
    price_max = max(all_prices)
    price_range = (price_max - price_min) if price_max != price_min \
                  else abs(price_max) * 0.1 or 1.0

    # ── Evenly distribute label y-positions ──
    pad_top = price_range * 0.30
    pad_bot = price_range * 0.30

    min_label_height = price_range * 0.055
    total_needed = min_label_height * (n - 1) if n > 1 else 0
    natural_span = (price_max + pad_top) - (price_min - pad_bot)

    if total_needed > natural_span and n > 1:
        extra = (total_needed - natural_span) / 2.0
        pad_top += extra
        pad_bot += extra

    label_bottom = price_min - pad_bot
    label_top = price_max + pad_top

    if n == 1:
        label_ys = [items[0][0]]
    else:
        step_y = (label_top - label_bottom) / (n - 1)
        label_ys = [label_bottom + step_y * i for i in range(n)]

    # ── Convert label y from data to axes fraction ──
    ylo, yhi = ax.get_ylim()
    y_span = (yhi - ylo) if (yhi - ylo) != 0 else 1.0

    def to_y_frac(y_val):
        return (y_val - ylo) / y_span

    # ── Label x in axes fraction: outside the right border ──
    # 1.0 = right edge of axes. >1.0 = in the existing margin space.
    # No chart resize, no xlim change — labels just overflow into
    # the empty area that already exists on the right side.
    near_frac = 1.10 #1.03 /موقع
    far_frac  = 1.10 #1.03 /موقع

    # Arrow starts at right edge of data
    arrow_x = xmax - 0.5

    # ── Collision detection ──
    label_half_h = price_range * 0.025

    def line_crosses_label(price_from, ly_to, other_ly):
        band_lo = other_ly - label_half_h
        band_hi = other_ly + label_half_h
        for t in (0.2, 0.4, 0.6, 0.8):
            y_at_t = price_from + t * (ly_to - price_from)
            if band_lo <= y_at_t <= band_hi:
                return True
        return False

    use_far = [False] * n
    for i in range(n):
        price_i = items[i][0]
        ly_i = label_ys[i]
        for j in range(n):
            if i == j:
                continue
            if line_crosses_label(price_i, ly_i, label_ys[j]):
                use_far[i] = True
                break

    for i in range(1, n):
        if use_far[i] and use_far[i - 1]:
            use_far[i - 1] = False

    # ── Draw annotations ──
    for idx, (price, text, color, bg, edge_clr, fsize) in enumerate(items):
        ly_frac = to_y_frac(label_ys[idx])
        x_frac = far_frac if use_far[idx] else near_frac
        

        ax.annotate(
            text,
            xy=(arrow_x, price),
            xycoords='data',
            xytext=(x_frac, ly_frac),
            textcoords='axes fraction',
            fontsize=fsize,
            color=color,
            ha='left',
            va='center',
            fontproperties=MPL_FONT_PROP,
            arrowprops=dict(
                arrowstyle='-',
                color=color,
                lw=0.7,
                shrinkA=0,
                shrinkB=0,
            ),
            bbox=dict(
                boxstyle='round,pad=0.22',
                facecolor=bg,
                edgecolor=edge_clr,
                alpha=0.92,
                linewidth=0.7,
            ),
            clip_on=False,
            zorder=8,
        )

########################################################################################################

def _get_pivots(d, order=5):
    d=d.tail(180).copy().reset_index(drop=True)
    h=d['High'].values.astype(float); l=d['Low'].values.astype(float)
    ph=argrelextrema(h,np.greater_equal,order=order)[0]; pl=argrelextrema(l,np.less_equal,order=order)[0]
    return {'highs':[(int(i),round(h[i],4)) for i in ph],'lows':[(int(i),round(l[i],4)) for i in pl]}


def make_main_chart(d, sup=None, res=None):
    sup=sup or []; res=res or []; d=d.tail(180).copy()
    p=d[['Open','High','Low','Close','Volume']].copy()
    mc=mpf.make_marketcolors(up='#26a69a',down='#ef5350',edge='inherit',wick='inherit',volume={'up':'#80cbc4','down':'#ef9a9a'})
    st=mpf.make_mpf_style(marketcolors=mc,gridstyle=':',gridcolor='#dddddd',rc={'axes.facecolor':'#FAFAFA'})
    plot_kwargs=dict(type='candle',style=st,volume=True,figsize=(14,7),returnfig=True,warn_too_much_data=9999)
    fig,ax=mpf.plot(p,**plot_kwargs); main_ax=ax[0]
    xmax=len(d); pivots=_get_pivots(d,order=5)
    _draw_sr_lines(main_ax,sup,res,xmax,d_ind=d,pivots=pivots)
    fig.subplots_adjust(right=0.80); return chart_bytes(fig)

def make_price_chart(d, sup=None, res=None):
    sup=sup or []; res=res or []; d=d.tail(180).copy()
    p=d[['Open','High','Low','Close','Volume']].copy()
    aps,labels=[],[]
    for col,clr,lbl in [('SMA20',BLUE_HEX,'SMA 20'),('SMA50',RED_HEX,'SMA 50'),('SMA100',VIOLET_HEX,'SMA 100'),('SMA200',BLACK_HEX,'SMA 200')]:
        if col in d and d[col].notna().sum()>10:
            aps.append(mpf.make_addplot(d[col],color=clr,width=1)); labels.append(lbl)
    mc=mpf.make_marketcolors(up='#26a69a',down='#ef5350',edge='inherit',wick='inherit',volume={'up':'#80cbc4','down':'#ef9a9a'})
    st=mpf.make_mpf_style(marketcolors=mc,gridstyle=':',gridcolor='#dddddd',rc={'axes.facecolor':'#FAFAFA'})
    plot_kwargs=dict(type='candle',style=st,volume=True,figsize=(14,7),returnfig=True,warn_too_much_data=9999)
    if aps: plot_kwargs['addplot']=aps
    fig,ax=mpf.plot(p,**plot_kwargs); main_ax=ax[0]
    if labels: main_ax.legend(labels,loc='upper left',fontsize=8,prop=MPL_FONT_PROP)
    xmax=len(d); pivots=_get_pivots(d,order=5)
    fig.subplots_adjust(right=0.95, left=0.05); return chart_bytes(fig)


def make_ema_chart(d, sup=None, res=None):
    sup=sup or []; res=res or []; d=d.tail(180).copy()
    p=d[['Open','High','Low','Close','Volume']].copy()
    aps,labels=[],[]
    for col,clr,lbl in [('EMA20',BLUE_HEX,'EMA 20'),('EMA50',RED_HEX,'EMA 50'),('EMA100',VIOLET_HEX,'EMA 100'),('EMA200',BLACK_HEX,'EMA 200')]:
        if col in d and d[col].notna().sum()>10:
            aps.append(mpf.make_addplot(d[col],color=clr,width=1)); labels.append(lbl)
    mc=mpf.make_marketcolors(up='#26a69a',down='#ef5350',edge='inherit',wick='inherit',volume={'up':'#80cbc4','down':'#ef9a9a'})
    st=mpf.make_mpf_style(marketcolors=mc,gridstyle=':',gridcolor='#dddddd',rc={'axes.facecolor':'#FAFAFA'})
    plot_kwargs=dict(type='candle',style=st,volume=True,figsize=(14,7),returnfig=True,warn_too_much_data=9999)
    if aps: plot_kwargs['addplot']=aps
    fig,ax=mpf.plot(p,**plot_kwargs); main_ax=ax[0]
    if labels: main_ax.legend(labels,loc='upper left',fontsize=2,prop=MPL_FONT_PROP)
    xmax=len(d); pivots=_get_pivots(d,order=5)
    fig.subplots_adjust(right=0.95, left=0.05); return chart_bytes(fig)


def make_tech_chart(d):
    d=d.tail(180).copy(); fig,(a1,a2,a3)=plt.subplots(3,1,figsize=(14,8.5),sharex=True); x=d.index
    r=d['RSI']; a1.plot(x,r,color='#7C4DFF',lw=1.5)
    a1.axhline(70,color=RED_HEX,ls='--',lw=.8,alpha=.7); a1.axhline(50,color='gray',ls='--',lw=.8,alpha=.7); a1.axhline(30,color='#43A047',ls='--',lw=.8,alpha=.7)
    a1.fill_between(x,r,70,where=(r>70),alpha=.25,color=RED_HEX); a1.fill_between(x,r,30,where=(r<30),alpha=.25,color='#43A047')
    a1.set_ylabel('RSI',fontproperties=MPL_FONT_PROP_BOLD); a1.set_ylim(0,100); a1.grid(True,alpha=.3)
    mh=d['MACD_H']; cols=['#26a69a' if v>=0 else '#ef5350' for v in mh.fillna(0)]
    a2.bar(x,mh,color=cols,width=.8,alpha=.6); a2.plot(x,d['MACD'],color=BLUE_HEX,lw=1.3,label='MACD')
    a2.plot(x,d['MACD_Sig'],color=ORANGE_HEX,lw=1.3,label=rtl('الإشارة')); a2.axhline(0,color='gray',lw=.5)
    a2.set_ylabel('MACD',fontproperties=MPL_FONT_PROP_BOLD); a2.legend(prop=MPL_FONT_PROP,fontsize=8); a2.grid(True,alpha=.3)
    a3.plot(x,d['ROC12'],color='#00897B',lw=1.3,label=rtl('ROC 12')); a3.axhline(0,color='gray',ls='--',lw=0.8,alpha=0.7)
    a3.fill_between(x,d['ROC12'],0,where=(d['ROC12']>0),alpha=0.2,color='#43A047'); a3.fill_between(x,d['ROC12'],0,where=(d['ROC12']<0),alpha=0.2,color=RED_HEX)
    a3.set_ylabel(rtl('ROC 12'),fontproperties=MPL_FONT_PROP_BOLD); a3.legend(prop=MPL_FONT_PROP,fontsize=8); a3.grid(True,alpha=.3); a3.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout(); return chart_bytes(fig)


def make_bb_chart(d):
    d=d.tail(180).copy(); p=d[['Open','High','Low','Close','Volume']].copy()
    aps=[]
    for col,clr,lbl in [('BB_U',RED_HEX,rtl('الحد العلوي')),('BB_M',ORANGE_HEX,rtl('المتوسط')),('BB_L','#43A047',rtl('الحد السفلي'))]:
        aps.append(mpf.make_addplot(d[col],color=clr,width=1.2,label=lbl))
    mc=mpf.make_marketcolors(up='#26a69a',down='#ef5350',edge='inherit',wick='inherit',volume={'up':'#80cbc4','down':'#ef9a9a'})
    st=mpf.make_mpf_style(marketcolors=mc,gridstyle=':',gridcolor='#dddddd',rc={'axes.facecolor':'#FAFAFA'})
    fig,ax=mpf.plot(p,type='candle',style=st,volume=True,figsize=(14,7),returnfig=True,warn_too_much_data=9999,addplot=aps)
    ax[0].legend(loc='upper left',fontsize=8,prop=MPL_FONT_PROP); return chart_bytes(fig)


def make_dd_chart(dd):
    fig,ax=plt.subplots(figsize=(14,3.4))
    ax.fill_between(dd.index,dd.values*100,0,color=RED_HEX,alpha=.35); ax.plot(dd.index,dd.values*100,color='#B71C1C',lw=1)
    ax.set_ylabel(rtl('التراجع %'),fontproperties=MPL_FONT_PROP_BOLD); ax.grid(True,alpha=.3); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout(); return chart_bytes(fig)


def make_volume_chart(d):
    d=d.tail(180).copy(); fig,ax=plt.subplots(figsize=(14,3.6)); x=d.index; vol=d['Volume']; avg=vol.rolling(20,min_periods=1).mean()
    cols=['#26a69a' if d['Close'].iloc[i]>=d['Open'].iloc[i] else '#ef5350' for i in range(len(d))]
    ax.bar(x,vol,color=cols,alpha=.5,width=.8); ax.plot(x,avg,color='#1565C0',lw=1.5,label=rtl('متوسط 20 يوم'))
    ax.set_ylabel(rtl('الحجم'),fontproperties=MPL_FONT_PROP_BOLD); ax.legend(prop=MPL_FONT_PROP,fontsize=8); ax.grid(True,alpha=.3); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout(); return chart_bytes(fig)


def make_gauge_chart(score):
    fig,(ax_gauge,ax_button)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[3,1]})
    ax_gauge.set_xlim(-1.6,1.6); ax_gauge.set_ylim(-0.45,1.45); ax_gauge.set_aspect('equal'); ax_gauge.axis('off')
    R_OUTER=1.00; R_INNER=0.55; R_MID=(R_OUTER+R_INNER)/2; R_TICK=R_OUTER+0.13; N_PTS=80
    segments=[(0,4,'#C62828',rtl('سلبي +')),(4,8,'#EF5350',rtl('سلبي')),(8,12,'#FFA726',rtl('حياد')),(12,16,'#66BB6A',rtl('إيجابي')),(16,20,'#2E7D32',rtl('إيجابي +'))]
    for low,high,color,label in segments:
        t_start=np.deg2rad(180-(low/20)*180); t_end=np.deg2rad(180-(high/20)*180); theta=np.linspace(t_start,t_end,N_PTS)
        xo,yo=R_OUTER*np.cos(theta),R_OUTER*np.sin(theta); xi,yi=R_INNER*np.cos(theta),R_INNER*np.sin(theta)
        vx=np.concatenate([xo,xi[::-1]]); vy=np.concatenate([yo,yi[::-1]]); ax_gauge.fill(vx,vy,color=color,alpha=0.90,zorder=2)
        for t_edge in [t_start,t_end]: ax_gauge.plot([R_INNER*np.cos(t_edge),R_OUTER*np.cos(t_edge)],[R_INNER*np.sin(t_edge),R_OUTER*np.sin(t_edge)],color='white',lw=1.5,zorder=3)
        t_mid=(t_start+t_end)/2; lx=R_MID*np.cos(t_mid); ly=R_MID*np.sin(t_mid)
        rotation=np.rad2deg(t_mid)
        if rotation>90: rotation-=180
        ax_gauge.text(lx,ly,label,ha='center',va='center',fontsize=20,fontproperties=MPL_FONT_PROP,color='white',fontweight='bold',rotation=rotation,zorder=4)
    theta_all=np.linspace(0,np.pi,200)
    xo_all=(R_OUTER+0.03)*np.cos(theta_all); yo_all=(R_OUTER+0.03)*np.sin(theta_all)
    xi_all=R_OUTER*np.cos(theta_all); yi_all=R_OUTER*np.sin(theta_all)
    vx_rim=np.concatenate([xo_all,xi_all[::-1]]); vy_rim=np.concatenate([yo_all,yi_all[::-1]]); ax_gauge.fill(vx_rim,vy_rim,color='#37474F',alpha=0.85,zorder=1)
    for n in range(1,21):
        t=np.deg2rad(180-(n/20)*180); ax_gauge.plot([R_OUTER*np.cos(t),(R_OUTER+0.04)*np.cos(t)],[R_OUTER*np.sin(t),(R_OUTER+0.04)*np.sin(t)],color='#37474F',lw=1.0,zorder=5)
        tx=R_TICK*np.cos(t); ty=R_TICK*np.sin(t); ax_gauge.text(tx,ty,str(n),ha='center',va='center',fontsize=6.2,color='#37474F',fontweight='bold',zorder=5)
    inner_bg=plt.Circle((0,0),R_INNER,color='white',zorder=2); ax_gauge.add_patch(inner_bg)
    norm_score=np.clip(score,0,20); needle_angle=np.deg2rad(180-(norm_score/20)*180)
    nx=0.88*np.cos(needle_angle); ny=0.88*np.sin(needle_angle)
    ax_gauge.annotate('',xy=(nx,ny),xytext=(0,0),arrowprops=dict(arrowstyle='->',color='#1A1A2E',lw=2.8))
    ax_gauge.plot(0,0,'o',color='#1A1A2E',markersize=9,zorder=6)
    ax_gauge.text(0,-0.18,f'{score}/20',ha='center',va='center',fontsize=14,fontproperties=MPL_FONT_PROP_BOLD,color='#1A1A2E')
    ax_button.axis('off'); ax_button.set_xlim(0,1); ax_button.set_ylim(0,1)
    rec,rec_color=recommendation(score)
    circle=mpatches.Circle((0.5,0.5),0.35,facecolor=rec_color,edgecolor='#333333',linewidth=2,transform=ax_button.transAxes)
    ax_button.add_patch(circle); ax_button.text(0.5,0.5,rtl(rec),ha='center',va='center',fontsize=25,fontproperties=MPL_FONT_PROP_BOLD,color='white',transform=ax_button.transAxes)
    ax_button.text(0.5,0.12,f'{score}/20',ha='center',va='center',fontsize=10,fontproperties=MPL_FONT_PROP,transform=ax_button.transAxes)
    plt.tight_layout(); return chart_bytes(fig)


def make_ichimoku_chart(d):
    d=d.tail(180).copy().reset_index(); xs=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(14,7)); ax.set_facecolor('#FAFAFA'); ax.grid(True,linestyle=':',color='#dddddd',alpha=0.7,zorder=0)
    W=0.4
    for i,row in d.iterrows():
        o,h,l,c=float(row['Open']),float(row['High']),float(row['Low']),float(row['Close'])
        bullish=c>=o; body_top=max(o,c); body_bottom=min(o,c)
        if bullish: body_color='none'; edge_color='#26a69a'; wick_color='#26a69a'
        else: body_color='#ef5350'; edge_color='#ef5350'; wick_color='#ef5350'
        ax.plot([i,i],[l,body_bottom],color=wick_color,lw=0.8,zorder=2); ax.plot([i,i],[body_top,h],color=wick_color,lw=0.8,zorder=2)
        rect=plt.Rectangle((i-W,body_bottom),2*W,body_top-body_bottom,facecolor=body_color,edgecolor=edge_color,linewidth=0.8,zorder=3); ax.add_patch(rect)
    ax.plot(xs,d['Tenkan'].values,color='#E91E63',lw=0.7,label=rtl('التنكن (9)'),zorder=4)
    ax.plot(xs,d['Kijun'].values,color='#1565C0',lw=0.7,label=rtl('الكيجن (26)'),zorder=4)
    sa=d['Senkou_A'].values; sb=d['Senkou_B'].values; valid=~(np.isnan(sa)|np.isnan(sb))
    if valid.sum()>1:
        xv=xs[valid]; sav,sbv=sa[valid],sb[valid]
        ax.fill_between(xv,sav,sbv,where=(sav>=sbv),alpha=0.2,color='#4CAF50',label=rtl('سحابة صاعدة'),zorder=1)
        ax.fill_between(xv,sav,sbv,where=(sav<sbv),alpha=0.2,color='#E53935',label=rtl('سحابة هابطة'),zorder=1)
        ax.plot(xv,sav,color='#4CAF50',lw=0.5,alpha=0.8,zorder=3); ax.plot(xv,sbv,color='#E53935',lw=0.5,alpha=0.8,zorder=3)
    if 'Chikou' in d.columns:
        chikou=d['Chikou'].values; valid_c=~np.isnan(chikou)
        if valid_c.sum()>1: ax.plot(xs[valid_c],chikou[valid_c],color='#FF6F00',lw=0.7,alpha=0.85,label=rtl('الشيكو (26)'),zorder=4)
    step=max(1,len(d)//6); tick_pos=xs[::step]
    tick_lbls=[str(d['Date'].iloc[i])[:7] if 'Date' in d.columns else str(d.index[i])[:7] for i in tick_pos]
    ax.set_xticks(tick_pos); ax.set_xticklabels(tick_lbls,rotation=30,fontsize=8); ax.set_xlim(-1,len(d))
    ax.set_ylabel(rtl('السعر'),fontproperties=MPL_FONT_PROP_BOLD); ax.legend(prop=MPL_FONT_PROP,fontsize=8,loc='upper left')
    plt.tight_layout(); return chart_bytes(fig)


def make_candle_pattern_chart(d, patterns):
    d=d.tail(60).copy(); p=d[['Open','High','Low','Close','Volume']].copy()
    mc=mpf.make_marketcolors(up='#26a69a',down='#ef5350',edge='inherit',wick='inherit',volume={'up':'#80cbc4','down':'#ef9a9a'})
    st=mpf.make_mpf_style(marketcolors=mc,gridstyle=':',gridcolor='#dddddd',rc={'axes.facecolor':'#FAFAFA'})
    fig,axlist=mpf.plot(p,type='candle',style=st,volume=False,figsize=(16,7),returnfig=True,warn_too_much_data=9999); ax=axlist[0]
    date_to_pos={str(dt.date()):i for i,dt in enumerate(d.index)}
    resolved=[]
    for date_lbl,ar_name,en_name,bullish in patterns:
        pos=date_to_pos.get(date_lbl)
        if pos is None: continue
        row_d=d.iloc[pos]; resolved.append({'pos':pos,'high':float(row_d['High']),'low':float(row_d['Low']),'name':ar_name,'bullish':bullish})
    if not resolved: plt.tight_layout(); return chart_bytes(fig)
    ylo,yhi=ax.get_ylim(); xlo,xhi=ax.get_xlim(); xspan=xhi-xlo; yspan=yhi-ylo
    col_right_x=xhi+xspan*0.06; col_left_x=xlo-xspan*0.06
    right_anns=[ann for i,ann in enumerate(resolved) if i%2==0]; left_anns=[ann for i,ann in enumerate(resolved) if i%2==1]
    def make_label_ys(count):
        if count==0: return []
        step=yspan/(count+1); return sorted([ylo+step*(k+1) for k in range(count)],reverse=True)
    right_ys=make_label_ys(len(right_anns)); left_ys=make_label_ys(len(left_anns))
    def draw_ann(ann,label_x,label_y,align,rad):
        pos=ann['pos']; bullish=ann['bullish']
        color='#1B5E20' if bullish is True else ('#B71C1C' if bullish is False else '#E65100')
        label=rtl(ann['name']); anchor_y=ann['high'] if bullish is not False else ann['low']
        ax.annotate(label,xy=(pos,anchor_y),xytext=(label_x,label_y),fontsize=8.5,color=color,ha=align,va='center',fontproperties=MPL_FONT_PROP,arrowprops=dict(arrowstyle='-|>',color=color,lw=1.1,mutation_scale=9,connectionstyle=f'arc3,rad={rad}'),bbox=dict(boxstyle='round,pad=0.32',facecolor='white',edgecolor=color,alpha=0.95,linewidth=1.0),clip_on=False,zorder=10)
    arcs_r=[0.25,0.15,0.35,0.10,0.20]; arcs_l=[-0.25,-0.15,-0.35,-0.10,-0.20]
    for k,ann in enumerate(right_anns): draw_ann(ann,col_right_x,right_ys[k],'left',arcs_r[k%len(arcs_r)])
    for k,ann in enumerate(left_anns): draw_ann(ann,col_left_x,left_ys[k],'right',arcs_l[k%len(arcs_l)])
    ax.set_xlim(col_left_x-xspan*0.32,col_right_x+xspan*0.32); fig.subplots_adjust(left=0.12,right=0.88)
    return chart_bytes(fig)


def make_cci_willr_chart(d):
    d=d.tail(180).copy(); fig,(a1,a2)=plt.subplots(2,1,figsize=(14,6),sharex=True); x=d.index
    cci=d['CCI']; a1.plot(x,cci,color='#7C4DFF',lw=1.3)
    a1.axhline(100,color=RED_HEX,ls='--',lw=0.8,alpha=0.7); a1.axhline(0,color='gray',ls='--',lw=0.8,alpha=0.5); a1.axhline(-100,color='#43A047',ls='--',lw=0.8,alpha=0.7)
    a1.fill_between(x,cci,100,where=(cci>100),alpha=0.2,color=RED_HEX); a1.fill_between(x,cci,-100,where=(cci<-100),alpha=0.2,color='#43A047')
    a1.set_ylabel('CCI (20)',fontproperties=MPL_FONT_PROP_BOLD); a1.grid(True,alpha=0.3)
    wr=d['WILLR']; a2.plot(x,wr,color='#0097A7',lw=1.3)
    a2.axhline(-20,color=RED_HEX,ls='--',lw=0.8,alpha=0.7); a2.axhline(-50,color='gray',ls='--',lw=0.8,alpha=0.5); a2.axhline(-80,color='#43A047',ls='--',lw=0.8,alpha=0.7)
    a2.fill_between(x,wr,-20,where=(wr>-20),alpha=0.2,color=RED_HEX); a2.fill_between(x,wr,-80,where=(wr<-80),alpha=0.2,color='#43A047')
    a2.set_ylabel('Williams %R',fontproperties=MPL_FONT_PROP_BOLD); a2.set_ylim(-105,5); a2.grid(True,alpha=0.3); a2.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout(); return chart_bytes(fig)
def make_alligator_chart(d):
    d = d.tail(180).copy()
    p = d[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    aps = []; labels = []
    for col, clr, lbl in [
        ('Alligator_Jaw',   '#1565C0', rtl('الفك (13,8)')),
        ('Alligator_Teeth', '#E91E63', rtl('الأسنان (8,5)')),
        ('Alligator_Lips',  '#4CAF50', rtl('الشفاه (5,3)')),
    ]:
        if col in d and d[col].notna().sum() > 10:
            aps.append(mpf.make_addplot(d[col], color=clr, width=1))
            labels.append(lbl)
    mc = mpf.make_marketcolors(up='#26a69a', down='#ef5350', edge='inherit',
                               wick='inherit', volume={'up': '#80cbc4', 'down': '#ef9a9a'})
    st = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', gridcolor='#dddddd',
                             rc={'axes.facecolor': '#FAFAFA'})
    kw = dict(type='candle', style=st, volume=False, figsize=(14, 7),
              returnfig=True, warn_too_much_data=9999)
    if aps:
        kw['addplot'] = aps
    fig, ax = mpf.plot(p, **kw)
    if labels:
        ax[0].legend(labels, loc='upper left', fontsize=8, prop=MPL_FONT_PROP)
    fig.subplots_adjust(right=0.95, left=0.05)
    return chart_bytes(fig)


def make_supertrend_chart(d):
    d = d.tail(180).copy()
    p = d[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    st_val, st_dir = _compute_supertrend(d)
    st_up   = st_val.where(st_dir == 1,  other=np.nan)
    st_down = st_val.where(st_dir == -1, other=np.nan)
    aps = []; labels = []
    if st_up.notna().any():
        aps.append(mpf.make_addplot(st_up, color='#4CAF50', width=1))
        labels.append(rtl('صاعد'))
    if st_down.notna().any():
        aps.append(mpf.make_addplot(st_down, color='#E53935', width=1))
        labels.append(rtl('هابط'))
    mc = mpf.make_marketcolors(up='#26a69a', down='#ef5350', edge='inherit',
                               wick='inherit', volume={'up': '#80cbc4', 'down': '#ef9a9a'})
    sty = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', gridcolor='#dddddd',
                              rc={'axes.facecolor': '#FAFAFA'})
    kw = dict(type='candle', style=sty, volume=False, figsize=(14, 7),
              returnfig=True, warn_too_much_data=9999)
    if aps:
        kw['addplot'] = aps
    fig, ax = mpf.plot(p, **kw)
    if labels:
        ax[0].legend(labels, loc='upper left', fontsize=8, prop=MPL_FONT_PROP)
    fig.subplots_adjust(right=0.95, left=0.05)
    return chart_bytes(fig)
# ─────────────────────────────────────────────────────────────
# 8. PDF REPORT CLASS
# ─────────────────────────────────────────────────────────────
PERIOD_AR = {'1 Day':'يوم','1 Week':'أسبوع','1 Month':'شهر','3 Months':'3 أشهر','6 Months':'6 أشهر','1 Year':'سنة','YTD':'منذ بداية السنة'}
RISK_AR = {'Daily Volatility':'التذبذب اليومي','Annual Volatility':'التذبذب السنوي','Sharpe Ratio':'نسبة شارب','Sortino Ratio':'نسبة سورتينو','Max Drawdown':'أقصى تراجع','Avg Daily Return':'متوسط العائد اليومي','Best Day':'أفضل يوم','Worst Day':'أسوأ يوم'}


class Report:
    def __init__(self, path, ticker, info, display_ticker=None):
        self.c = pdfcanvas.Canvas(path, pagesize=A4)
        self.c.setTitle(f'{ticker} Arabic Stock Report')
        self.tk = ticker; self.display_tk = display_ticker or ticker; self.info = info; self.pn = 0

    def _font(self, bold=False, size=10):
        self.c.setFont(AR_FONT_BOLD if bold else AR_FONT, size)

    def _bar(self, title):
        self.pn += 1; c = self.c
        c.setFillColor(NAVY); c.rect(0, PAGE_H-34*mm, PAGE_W, 34*mm, fill=1, stroke=0)
        c.setFillColor(TEAL); c.rect(0, PAGE_H-36*mm, PAGE_W, 2*mm, fill=1, stroke=0)
        c.setFillColor(WHITE); self._font(True, 15); c.drawRightString(PAGE_W-MG, PAGE_H-18*mm, rtl(title))
        self._font(False, 9); c.drawString(MG, PAGE_H-14*mm, self.display_tk); c.drawString(MG, PAGE_H-22*mm, datetime.now().strftime('%Y-%m-%d'))

    def _foot(self):
        c = self.c; c.setFillColor(LGRAY); c.rect(0, 0, PAGE_W, 10*mm, fill=1, stroke=0)
        c.setFillColor(DGRAY); self._font(False, 7); c.drawString(MG, 4*mm, self.display_tk); c.drawRightString(PAGE_W-MG, 4*mm, rtl(f'الصفحة {self.pn}'))

    def _stitle(self, y, t):
        c = self.c; c.setFillColor(NAVY); self._font(True, 11); c.drawRightString(PAGE_W-MG, y, rtl(t))
        c.setStrokeColor(TEAL); c.setLineWidth(1.4); c.line(MG, y-4, PAGE_W-MG, y-4); return y-18

    def _box(self, x, y, bw, bh, lbl, val, clr=None):
        c = self.c; c.setFillColor(LGRAY); c.roundRect(x, y, bw, bh, 5, fill=1, stroke=0)
        c.setFillColor(DGRAY); self._font(False, 8); c.drawCentredString(x+bw/2, y+bh-14, tx(lbl))
        if isinstance(val, (int, float)): val_str, val_clr = fmt_n(val)
        else: val_str = str(val) if val is not None else '-'; val_clr = None
        if val_clr: fill_color = val_clr
        elif clr:
            fill_color = HexColor(clr) if isinstance(clr, str) else clr
        else: fill_color = NAVY
        c.setFillColor(fill_color); self._font(True, 12.5); c.drawCentredString(x+bw/2, y+8, tx(val_str))

    def _table(self, y, rows, cw_list, sig_mode=False, score_mode=False):
        c = self.c; rh = 16; total_w = sum(cw_list)
        for i, row in enumerate(rows):
            ry = y - i*rh
            if i==0: bg,fg,is_bold = NAVY,WHITE,True
            elif i%2==1: bg,fg,is_bold = LGRAY,TXTDARK,False
            else: bg,fg,is_bold = WHITE,TXTDARK,False
            c.setFillColor(bg); c.rect(MG, ry-4, total_w, rh, fill=1, stroke=0)
            sx=MG; c.setStrokeColor(HexColor('#D8DEE9')); c.setLineWidth(0.5)
            for col_w in cw_list[:-1]:
                sx+=col_w; c.line(sx, ry-4, sx, ry-4+rh)
            cx=MG
            for j, cell in enumerate(row):
                fill=fg; is_cell_bold=is_bold
                if i>0 and j==0 and str(cell).startswith('-') and not sig_mode and not score_mode: fill=RED
                if i>0 and sig_mode and j==0:
                    raw=str(cell)
                    if 'إيجابي' in raw: fill=GREEN
                    elif 'سلبي' in raw: fill=RED
                    else: fill=ORANGE
                    is_cell_bold=True
                if i>0 and score_mode and j==0:
                    if cell=='✓': fill=GREEN
                    elif cell=='✗': fill=RED
                    is_cell_bold=True
                c.setFillColor(fill); self._font(is_cell_bold, 8); c.drawRightString(cx+cw_list[j]-4, ry+2, tx(cell)); cx+=cw_list[j]
        return y - len(rows)*rh - 6

    def _img(self, y, buf, max_h):
        c = self.c; buf.seek(0); img = ImageReader(buf); iw,ih = img.getSize()
        ratio=ih/iw; dw=CW; dh=dw*ratio
        if dh>max_h: dh=max_h; dw=dh/ratio
        x=MG+(CW-dw)/2; c.drawImage(img, x, y-dh-2, dw, dh); return y-dh-8

    def _wrap_arabic_text(self, text, max_width, font_size):
        words=str(text).split(); lines=[]; current_line=[]
        for word in words:
            test_shaped=rtl(' '.join(current_line+[word]))
            line_width=self.c.stringWidth(test_shaped, AR_FONT, font_size)
            if line_width<=max_width: current_line.append(word)
            else:
                if current_line: lines.append(rtl(' '.join(current_line)))
                current_line=[word]
        if current_line: lines.append(rtl(' '.join(current_line)))
        return lines

    def cover(self, price, chg, info, rec_txt, rec_color, score):
        c=self.c; self.pn+=1
        c.setFillColor(NAVY); c.rect(0, PAGE_H-78*mm, PAGE_W, 78*mm, fill=1, stroke=0)
        c.setFillColor(TEAL); c.rect(0, PAGE_H-80*mm, PAGE_W, 2*mm, fill=1, stroke=0)
        company_name = (COMPANY_NAMES.get(self.tk)
                        or safe(info, 'longName', safe(info, 'shortName', self.display_tk))
                        or self.display_tk)
        company_name = short_text(str(company_name), 42)
        c.setFillColor(WHITE); self._font(True,23); c.drawRightString(PAGE_W-MG, PAGE_H-22*mm, rtl('تقرير تحليل سهم'))
        self._font(True,18); c.drawRightString(PAGE_W-MG, PAGE_H-39*mm, tx(company_name))
        self._font(False,11); c.drawRightString(PAGE_W-MG, PAGE_H-52*mm, tx(f'{self.display_tk} | {safe(info,"exchange","-")}'))
        self._font(False,9); c.drawString(MG, PAGE_H-18*mm, datetime.now().strftime('%Y-%m-%d'))
        c.setFillColor(HexColor(rec_color)); c.roundRect(MG, PAGE_H-58*mm, 60*mm, 14*mm, 8, fill=1, stroke=0)
        # c.setFillColor(WHITE); self._font(True,11); c.drawCentredString(MG+30*mm, PAGE_H-53*mm, rtl(rec_txt))
        # self._font(False,8); c.drawCentredString(MG+30*mm, PAGE_H-57*mm, rtl(f'النتيجة {score}/20'))
        #c.setFillColor(WHITE); self._font(True,11); c.drawCentredString(PAGE_W/2, PAGE_H-53*mm, rtl(rec_txt))
        #self._font(False,8); c.drawCentredString(PAGE_W/2, PAGE_H-57*mm, rtl(f'النتيجة {score}/20'))
        c.setFillColor(WHITE); self._font(True,11); c.drawCentredString(MG+30*mm, PAGE_H-50*mm, rtl(rec_txt))
        self._font(False,8); c.drawCentredString(MG+30*mm, PAGE_H-54*mm, rtl(f'النتيجة {score}/20'))
        
        
        col_bw=CW/3-4*mm; col_bh=18*mm; col_gap=4*mm
        x1=MG; x2=MG+col_bw+col_gap; x3=MG+2*(col_bw+col_gap)
        y1=PAGE_H-110*mm; y2=y1-col_bh-col_gap; y3=y2-col_bh-col_gap; y4=y3-col_bh-col_gap
        self._box(x1,y1,col_bw,col_bh,'السعر الحالي',price)
        self._box(x2,y1,col_bw,col_bh,'التغير اليومي',f'{chg:+.2f}%',clr=GREEN_HEX if chg>=0 else RED_HEX)
        self._box(x3,y1,col_bw,col_bh,'القيمة السوقية',fmt_n(safe(info,'marketCap'))[0])
        pe=safe(info,'trailingPE'); eps=safe(info,'trailingEps'); dy=safe(info,'dividendYield')
        self._box(x1,y2,col_bw,col_bh,'مكرر الربحية',f'{float(pe):.2f}' if pe else '-')
        eps_val=float(eps) if eps else None; eps_str=f'{eps_val:.2f}' if eps_val is not None else '-'
        eps_color=GREEN_HEX if (eps_val is not None and eps_val>=0) else RED_HEX if eps_val is not None else None
        self._box(x2,y2,col_bw,col_bh,'ربحية السهم',eps_str,clr=eps_color)
        self._box(x3,y2,col_bw,col_bh,'عائد التوزيعات',fmt_p(dy)[0] if dy else '-')
        pb=safe(info,'priceToBook'); roe=safe(info,'returnOnEquity'); beta=safe(info,'beta')
        self._box(x1,y3,col_bw,col_bh,'مضاعف القيمة الدفترية',f'{float(pb):.2f}' if pb else '-')
        #self._box(x2,y3,col_bw,col_bh,'العائد على حقوق المساهمين',fmt_p(roe)[0] if roe else '-')
        roe = safe(info, 'returnOnEquity')
        self._box(x2, y3, col_bw, col_bh, 'العائد على حقوق المساهمين', fmt_p(roe)[0] if roe else '-')
        roa = safe(info, 'returnOnAssets')
        self._box(x3, y3, col_bw, col_bh, 'العائد على الأصول', fmt_p(roa)[0] if roa else '-')
        #self._box(x2,y3,col_bw,col_bh,'العائد على الاصول',fmt_p(ROAVAL)[0] if ROAVAL else '-')
        #self._box(x3,y3,col_bw,col_bh,'بيتا',f'{float(beta):.2f}' if beta else '-')

        self._box(x1,y4,col_bw,col_bh,'حجم التداول',fmt_n(safe(info,'volume'),d=0)[0])
        val_str = fmt_n(safe(info,'tradingValue'),d=0)[0] if safe(info,'tradingValue') else '-'
        self._box(x2,y4,col_bw,col_bh,'قيمة التداول',val_str)
        trades_str = fmt_n(safe(info,'tradesCount'),d=0)[0] if safe(info,'tradesCount') else '-'
        self._box(x3,y4,col_bw,col_bh,'عدد الصفقات',trades_str)
        w52h=safe(info,'fiftyTwoWeekHigh'); w52l=safe(info,'fiftyTwoWeekLow')
        if w52h and w52l and float(w52h)!=float(w52l):
            bar_y=y4-12*mm; c.setFillColor(NAVY); self._font(True,8); c.drawRightString(PAGE_W-MG, bar_y+2, rtl('نطاق 52 أسبوع'))
            bar_x=MG; bar_w=CW; bar_h=5*mm; bar_y2=bar_y-bar_h-2
            c.setFillColor(HexColor('#ECEFF1')); c.roundRect(bar_x, bar_y2, bar_w, bar_h, 3, fill=1, stroke=0)
            pos=(price-float(w52l))/(float(w52h)-float(w52l)); pos=max(0.0,min(1.0,pos)); fill_w=bar_w*pos
            fill_c=HexColor(RED_HEX) if pos<0.35 else (HexColor(GREEN_HEX) if pos>0.65 else HexColor(ORANGE_HEX))
            c.setFillColor(fill_c); c.roundRect(bar_x, bar_y2, max(fill_w,4), bar_h, 3, fill=1, stroke=0)
            c.setFillColor(DGRAY); self._font(False,7); c.drawString(bar_x, bar_y2-9, f'{float(w52l):.2f}'); c.drawRightString(bar_x+bar_w, bar_y2-9, f'{float(w52h):.2f}')
            c.setFillColor(NAVY); self._font(True,7); c.drawCentredString(bar_x+bar_w/2, bar_y2-9, f'{pos*100:.0f}%'); y_after=bar_y2-12*mm
        else: y_after=y4-6*mm
        y=y_after; y=self._stitle(y,'معلومات الشركة')
        sector=short_text(safe(info,'sector','-') or '-',26); industry=short_text(safe(info,'industry','-') or '-',26)
        items=[('القطاع',sector),('الصناعة',industry),('العملة',safe(info,'currency','SAR') or '-'),('متوسط الحجم',fmt_n(safe(info,'averageVolume'),d=0)[0]),('أعلى 52 أسبوع',fmt_n(safe(info,'fiftyTwoWeekHigh'))[0]),('أدنى 52 أسبوع',fmt_n(safe(info,'fiftyTwoWeekLow'))[0]),('الأسهم القائمة',fmt_n(safe(info,'sharesOutstanding'),d=0)[0]),('الأسهم الحرة',fmt_n(safe(info,'floatShares'),d=0)[0])]
        half=CW/2
        for idx,(lbl,val) in enumerate(items):
            col=idx%2; row=idx//2; xr=MG+(col+1)*half-5; yy=y-row*18
            c.setFillColor(NAVY); self._font(True,8.5); c.drawRightString(xr, yy, rtl(f'{lbl}:'))
            c.setFillColor(TXTDARK); self._font(False,8.5); c.drawRightString(xr-85, yy, tx(val))
        c.setFillColor(DGRAY); self._font(False,7); c.drawCentredString(PAGE_W/2, 14*mm, rtl('هذا التقرير لأغراض معلوماتية فقط وليس توصية استثمارية.'))
        self._foot(); c.showPage()

    ########################################################################################
    def main_charts_page(self, main_img, sma_img, ema_img, alligator_img, supertrend_img):
        self._bar('الرسم البياني')
        self._foot()
        c = self.c
        y = PAGE_H - 44 * mm
    
        # ── Section 1: الدعوم والمقاومات (full-width) ──
        y = self._stitle(y, 'الدعوم والمقاومات')
        y = self._img(y, main_img, 78 * mm)
        
        # Add 1cm spacing here
        y -= 10 * mm
    
        # ── Section 2: SMA (right) | EMA (left) side-by-side ──
        mid_x = MG + CW / 2
        right_title_x = PAGE_W - MG
        left_title_x  = mid_x - 4 * mm
    
        c.setFillColor(NAVY); self._font(True, 9)
        c.drawRightString(right_title_x, y,
                          rtl('المتوسطات المتحركة البسيطة (SMA)'))
        c.drawRightString(left_title_x, y,
                          rtl('المتوسطات المتحركة الأسية (EMA)'))
        c.setStrokeColor(TEAL); c.setLineWidth(1.0)
        c.line(mid_x + 2 * mm, y - 3, PAGE_W - MG, y - 3)
        c.line(MG,             y - 3, mid_x - 2 * mm, y - 3)
        y -= 8 * mm
    
        sma_img.seek(0); img_sma = ImageReader(sma_img)
        ema_img.seek(0); img_ema = ImageReader(ema_img)
        dw = (CW / 2) - 3 * mm
        maxh = 58 * mm
    
        ratio_sma = img_sma.getSize()[1] / img_sma.getSize()[0]
        dh_sma = min(dw * ratio_sma, maxh)
        dw_sma = dh_sma / ratio_sma
    
        ratio_ema = img_ema.getSize()[1] / img_ema.getSize()[0]
        dh_ema = min(dw * ratio_ema, maxh)
        dw_ema = dh_ema / ratio_ema
    
        x_sma = PAGE_W - MG - dw_sma          # right
        x_ema = MG                              # left
        c.drawImage(img_sma, x_sma, y - dh_sma, dw_sma, dh_sma)
        c.drawImage(img_ema, x_ema, y - dh_ema, dw_ema, dh_ema)
        y -= max(dh_sma, dh_ema) + 5 * mm    
###################################################################################
        # ── Section 3: Alligator (right) | Supertrend (left) side-by-side ──
        c.setFillColor(NAVY); self._font(True, 9)
        c.drawRightString(right_title_x, y,
                          rtl('مؤشر التمساح (Alligator)'))
        c.drawRightString(left_title_x, y,
                          rtl('مؤشر السوبر تريند (Supertrend)'))
        c.setStrokeColor(TEAL); c.setLineWidth(1.0)
        c.line(mid_x + 2 * mm, y - 3, PAGE_W - MG, y - 3)
        c.line(MG,             y - 3, mid_x - 2 * mm, y - 3)
        y -= 8 * mm

        alligator_img.seek(0);  img_alg = ImageReader(alligator_img)
        supertrend_img.seek(0); img_st  = ImageReader(supertrend_img)

        ratio_alg = img_alg.getSize()[1] / img_alg.getSize()[0]
        dh_alg = min(dw * ratio_alg, maxh)
        dw_alg = dh_alg / ratio_alg

        ratio_st = img_st.getSize()[1] / img_st.getSize()[0]
        dh_st = min(dw * ratio_st, maxh)
        dw_st = dh_st / ratio_st

        x_alg = PAGE_W - MG - dw_alg           # right
        x_st  = MG                               # left
        c.drawImage(img_alg, x_alg, y - dh_alg, dw_alg, dh_alg)
        c.drawImage(img_st,  x_st,  y - dh_st,  dw_st,  dh_st)

        self.c.showPage()

    def tech_page(self, tech_img, bb_img):
        self._bar('المؤشرات الفنية'); self._foot()
        y=PAGE_H-44*mm; y=self._stitle(y,'RSI و MACD و ROC 12'); y=self._img(y, tech_img, 113*mm)
        y=self._stitle(y,'نطاقات بولنجر'); self._img(y, bb_img, 113*mm); self.c.showPage()

    def perf_page(self, pers, risk, dd_img, vol_img, score_criteria, total_score):
        self._bar('الأداء والمخاطر'); self._foot()
        y=PAGE_H-44*mm; y=self._stitle(y,'العوائد حسب الفترة')
        rows=[['القيمة','الفترة']]
        for k,v in pers.items(): rows.append([f'{v:+.2f}%',PERIOD_AR.get(k,k)])
        y=self._table(y,rows,[CW*0.38,CW*0.62]); y=self._stitle(y,'مقاييس المخاطر')
        rows2=[['القيمة','المقياس']]
        for k,v in risk.items(): rows2.append([str(v),RISK_AR.get(k,k)])
        y=self._table(y,rows2,[CW*0.38,CW*0.62]); y=self._stitle(y,'منحنى التراجع'); self._img(y,dd_img,58*mm); self.c.showPage()
        self._bar('تحليل الحجم'); self._foot()
        y2=PAGE_H-44*mm; y2=self._stitle(y2,'الحجم اليومي مقابل متوسط 20 يوم'); y2=self._img(y2,vol_img,100*mm)
        y_table=y2-6*mm
        if y_table>80*mm:
            y_table=self._stitle(y_table,f'جدول نقاط النتيجة ({total_score}/20)')
            rows_score=[['النقاط','الحالة','البند']]
            for lbl,(symbol,pt) in score_criteria.items():
                status=rtl('نعم ✓') if pt==1 else rtl('لا ✗')
                rows_score.append([str(pt),status,rtl(short_text(lbl,35))])
            rows_score.append([str(total_score),rtl('من 20'),rtl('الإجمالي')])
            self._table(y_table,rows_score,[CW*0.15,CW*0.30,CW*0.55],score_mode=True)
        else:
            self.c.showPage(); self._bar('جدول نقاط النتيجة'); self._foot()
            y_table=PAGE_H-44*mm; y_table=self._stitle(y_table,f'جدول نقاط النتيجة ({total_score}/20)')
            rows_score=[['النقاط','الحالة','البند']]
            for lbl,(symbol,pt) in score_criteria.items():
                status=rtl('نعم ✓') if pt==1 else rtl('لا ✗')
                rows_score.append([str(pt),status,rtl(short_text(lbl,35))])
            rows_score.append([str(total_score),rtl('من 20'),rtl('الإجمالي')])
            self._table(y_table,rows_score,[CW*0.15,CW*0.30,CW*0.55],score_mode=True)
        self.c.showPage()

    def fund_page(self, info):
        self._bar('التحليل الأساسي'); self._foot()
        y=PAGE_H-44*mm; y=self._stitle(y,'التقييم')
        val_items=[(safe(info,'trailingPE','-'),'Trailing P/E'),(safe(info,'forwardPE','-'),'Forward P/E'),(safe(info,'priceToBook','-'),'Price / Book'),(safe(info,'priceToSalesTrailing12Months','-'),'Price / Sales'),(safe(info,'enterpriseToEbitda','-'),'EV / EBITDA'),(safe(info,'enterpriseToRevenue','-'),'EV / Revenue'),(safe(info,'pegRatio','-'),'PEG Ratio')]
        val_rows=[['القيمة','البند']]
        for v,lbl in val_items:
            val_rows.append([f'{v:.2f}' if isinstance(v,(int,float)) else str(v),lbl])
        y=self._table(y,val_rows,[CW*0.40,CW*0.60]); y=self._stitle(y,'الربحية')
        prof_rows=[['القيمة','البند'],[fmt_n(safe(info,'totalRevenue'))[0],'الإيرادات'],[fmt_n(safe(info,'netIncomeToCommon'))[0],'صافي الدخل'],[fmt_n(safe(info,'ebitda'))[0],'EBITDA'],[fmt_p(safe(info,'grossMargins'))[0],'هامش إجمالي'],[fmt_p(safe(info,'operatingMargins'))[0],'هامش تشغيلي'],[fmt_p(safe(info,'profitMargins'))[0],'هامش صافي'],[fmt_p(safe(info,'returnOnEquity'))[0],'ROE'],[fmt_p(safe(info,'returnOnAssets'))[0],'ROA']]
        y=self._table(y,prof_rows,[CW*0.40,CW*0.60]); y=self._stitle(y,'المركز المالي')
        fin_items=[(fmt_n(safe(info,'totalCash'))[0],'إجمالي النقد'),(fmt_n(safe(info,'totalDebt'))[0],'إجمالي الدين'),(safe(info,'debtToEquity','-'),'Debt / Equity'),(safe(info,'currentRatio','-'),'Current Ratio'),(safe(info,'quickRatio','-'),'Quick Ratio'),(fmt_n(safe(info,'bookValue'))[0],'القيمة الدفترية للسهم')]
        fin_rows=[['القيمة','البند']]
        for v,lbl in fin_items:
            fin_rows.append([f'{v:.2f}' if isinstance(v,(int,float)) else str(v),lbl])
        y=self._table(y,fin_rows,[CW*0.40,CW*0.60])
        if y<60*mm: self.c.showPage(); self._bar('التحليل الأساسي (تابع)'); self._foot(); y=PAGE_H-44*mm
        y=self._stitle(y,'التوزيعات والأسهم')
        div_rows=[['القيمة','البند'],[fmt_n(safe(info,'dividendRate'))[0],'معدل التوزيع'],[fmt_p(safe(info,'dividendYield'))[0],'عائد التوزيع'],[fmt_p(safe(info,'payoutRatio'))[0],'نسبة التوزيع'],[fmt_n(safe(info,'sharesOutstanding'),d=0)[0],'الأسهم القائمة'],[fmt_n(safe(info,'floatShares'),d=0)[0],'الأسهم الحرة']]
        self._table(y,div_rows,[CW*0.40,CW*0.60]); self.c.showPage()

    def signal_page(self, gauge_img, sig, score, sup, res, d):
        self._bar('الإشارات والتحليل'); self._foot()
        c=self.c; y=PAGE_H-44*mm; y=self._stitle(y,'مؤشر التحليل'); y=self._img(y,gauge_img,50*mm)
        c.setFillColor(TXTDARK); self._font(False,9); c.drawRightString(PAGE_W-MG, y-2, rtl(f'النتيجة الكلية: {score}/20')); y-=14
        y=self._stitle(y,'ملخص الإشارات الفنية')
        rows=[['التحليل','الإشارة','المؤشر']]
        for ind_name,(txt_signal,direction) in sig.items(): rows.append([decision_text(direction),txt_signal,ind_name])
        y=self._table(y,rows,[CW*0.18,CW*0.38,CW*0.44],sig_mode=True); y=self._stitle(y,'الدعم والمقاومة')
        sup_txt=' | '.join(f'{s:.2f}' for s in sup) if sup else 'N/A'; res_txt=' | '.join(f'{r:.2f}' for r in res) if res else 'N/A'
        c.setFillColor(GREEN); self._font(True,9); c.drawRightString(PAGE_W-MG, y, rtl(f'الدعوم: {sup_txt}')); y-=16
        c.setFillColor(RED); self._font(True,9); c.drawRightString(PAGE_W-MG, y, rtl(f'المقاومات: {res_txt}')); y-=22
        if y<100*mm: self.c.showPage(); self._bar('القيم الحالية للمؤشرات'); self._foot(); y=PAGE_H-44*mm
        y=self._stitle(y,'القيم الحالية للمؤشرات'); last=d.iloc[-1]
        rows2=[['القيمة','المؤشر'],[f"{float(last['Close']):.2f}",'سعر الإغلاق'],[f"{float(last['SMA20']):.2f}" if pd.notna(last['SMA20']) else '-','SMA 20'],[f"{float(last['SMA50']):.2f}" if pd.notna(last['SMA50']) else '-','SMA 50'],[f"{float(last['RSI']):.2f}" if pd.notna(last['RSI']) else '-','RSI'],[f"{float(last['MACD']):.4f}" if pd.notna(last['MACD']) else '-','MACD'],[f"{float(last['ATR']):.2f}" if pd.notna(last['ATR']) else '-','ATR'],[f"{float(last['ADX']):.1f}" if pd.notna(last['ADX']) else '-','ADX'],[f"{float(last['VWAP']):.2f}" if pd.notna(last['VWAP']) else '-','VWAP'],[f"{float(last['CCI']):.1f}" if pd.notna(last['CCI']) else '-','CCI (20)'],[f"{float(last['WILLR']):.1f}" if pd.notna(last['WILLR']) else '-','Williams %R']]
        self._table(y,rows2,[CW*0.35,CW*0.65])
        c.setFillColor(DGRAY); self._font(False,6.7); c.drawCentredString(PAGE_W/2, 16*mm, rtl('هذا التقرير آلي لأغراض معلوماتية فقط وليس نصيحة استثمارية.')); self.c.showPage()

    def ichimoku_page(self, ichimoku_img, pattern_img):
        self._bar('الإيشيموكو ونماذج الشموع'); self._foot()
        y=PAGE_H-44*mm; y=self._stitle(y,'مخطط الإيشيموكو (Ichimoku Cloud)'); y=self._img(y,ichimoku_img,100*mm)
        y=self._stitle(y,'الشموع اليابانية (آخر 60 يوماً) مع النماذج المرصودة'); self._img(y,pattern_img,100*mm); self.c.showPage()

    def cci_willr_page(self, cci_img, patterns, divergences, d):
        self._bar('مؤشرات إضافية: CCI وWilliams %R'); self._foot()
        c=self.c; y=PAGE_H-44*mm; y=self._stitle(y,'CCI (20) وWilliams %R (14)'); y=self._img(y,cci_img,90*mm); y-=6*mm
        last=d.iloc[-1]
        cci_v=float(last['CCI']) if pd.notna(last['CCI']) else None; willr_v=float(last['WILLR']) if pd.notna(last['WILLR']) else None
        osc_rows=[['القيمة','المؤشر'],[f'{cci_v:.1f}' if cci_v is not None else '-','CCI (20)'],[f'{willr_v:.1f}' if willr_v is not None else '-','Williams %R (14)']]
        y=self._table(y,osc_rows,[CW*0.35,CW*0.65]); y=self._stitle(y,'التباعد بين السعر والمؤشرات (Divergences)')
        if divergences:
            div_rows=[['النوع','المؤشر']]
            for ind,ar_type,en_type in divergences: div_rows.append([ar_type,ind])
            y=self._table(y,div_rows,[CW*0.60,CW*0.40])
        else:
            c.setFillColor(DGRAY); self._font(False,8.5); c.drawRightString(PAGE_W-MG, y, rtl('لا يوجد تباعد مرصود.')); y-=16
        y=self._stitle(y,'نماذج الشموع اليابانية المرصودة')
        if patterns:
            pat_rows=[['التوجه','النموذج','التاريخ']]
            for date_lbl,ar_name,en_name,bullish in patterns:
                direction='صعودي' if bullish is True else ('هبوطي' if bullish is False else 'محايد'); pat_rows.append([direction,ar_name,date_lbl])
            y=self._table(y,pat_rows,[CW*0.20,CW*0.45,CW*0.35],sig_mode=True)
        else:
            c.setFillColor(DGRAY); self._font(False,8.5); c.drawRightString(PAGE_W-MG, y, rtl('لم يُرصد نموذج شموع بارز.'))
        self.c.showPage()

    def review_page(self, review_sections, score):
        self._bar('المراجعة الفنية الشاملة'); self._foot()
        c=self.c; y=PAGE_H-44*mm; line_h=13; para_gap=8; section_gap=6; font_size_body=9; max_text_width=CW-4*mm
        strip_h=10*mm; strip_y=y-strip_h
        if score>=14:   strip_fill=HexColor('#1B5E20')
        elif score>=10: strip_fill=HexColor('#1B2A4A')
        elif score>=7:  strip_fill=HexColor('#E65100')
        else:           strip_fill=HexColor('#B71C1C')
        c.setFillColor(strip_fill); c.roundRect(MG, strip_y, CW, strip_h, 5, fill=1, stroke=0)
        #yasir c.setFillColor(WHITE); self._font(True,9); c.drawCentredString(PAGE_W/2, strip_y+3, rtl(f'نتيجة التحليل الفني: {score} من أصل 20 نقطة')); y=strip_y-10*mm
        c.setFillColor(WHITE); self._font(True,12); c.drawCentredString(PAGE_W/2, strip_y + (strip_h - font_size_body) / 2, rtl(f'نتيجة التحليل الفني: {score} من أصل 20 نقطة')); y=strip_y-10*mm
        for section_title,paragraph in review_sections:
            if y<40*mm: c.showPage(); self._bar('المراجعة الفنية الشاملة (تابع)'); self._foot(); y=PAGE_H-44*mm
            y=self._stitle(y,section_title); y+=4
            lines=self._wrap_arabic_text(paragraph,max_text_width,font_size_body)
            c.setFillColor(TXTDARK); self._font(False,font_size_body)
            for line in lines:
                if y<25*mm: c.showPage(); self._bar('المراجعة الفنية الشاملة (تابع)'); self._foot(); y=PAGE_H-44*mm
                c.drawRightString(PAGE_W-MG, y, line); y-=line_h
            y-=para_gap+section_gap
        c.setFillColor(DGRAY); self._font(False,6.5)
        c.drawCentredString(PAGE_W/2, 16*mm, rtl('هذا التقرير آلي لأغراض معلوماتية فقط وليس نصيحة استثمارية.'))
        c.drawCentredString(PAGE_W/2, 12*mm, rtl('الأداء السابق لا يضمن النتائج المستقبلية. قم دائماً ببحثك الخاص.')); c.showPage()

    def save(self):
        self.c.save()

# ─────────────────────────────────────────────────────────────
# 9. ANALYZER BOT — generate PDF in thread executor
# ─────────────────────────────────────────────────────────────
_executor = ThreadPoolExecutor(max_workers=4)

def _build_report_sync(ticker_input: str, lang: str = 'ar'):
    """
    Build a full PDF technical report for the given ticker.
    All labels, section headers, and text adapt to the chosen language.
    """
    # ── 1. Resolve ticker ──────────────────────────────────────────
    ticker = find_ticker(ticker_input)
    if ticker is None:
        # Try appending .SR
        candidate = ticker_input.upper()
        if not candidate.endswith('.SR'):
            candidate = candidate + '.SR'
        if candidate in COMPANY_NAMES:
            ticker = candidate
        else:
            raise ValueError(
                f"❌ لم يتم التعرف على الرمز: {ticker_input}"
                if lang == 'ar'
                else f"❌ Symbol not recognised: {ticker_input}"
            )

    display_ticker = ticker.split('.')[0]

    # ── 2. Fetch data ──────────────────────────────────────────────
    df, df2, info = fetch_data(ticker)
    if df is None or df.empty:
        raise ValueError(
            f"❌ لا تتوفر بيانات للرمز: {ticker}"
            if lang == 'ar'
            else f"❌ No data available for: {ticker}"
        )

    # ── 3. Compute indicators / signals / score ────────────────────
    d                    = compute_indicators(df)
    pers, risk, dd       = compute_performance(df, df2)
    criteria, score      = compute_score_criteria(d, lang=lang)
    sig, signal_score    = gen_signals(d, lang=lang)
    rec_text, rec_color  = recommendation(score, lang=lang)
    patterns             = detect_candle_patterns(df, lang=lang)

    last      = d.iloc[-1]
    price_now = float(last['Close'])
    company   = get_name(ticker)

    # ── 4. PDF label shortcuts ─────────────────────────────────────
    L = TRANSLATIONS['pdf'][lang]   # dict of all PDF labels in chosen lang

    # ── 5. Build charts ────────────────────────────────────────────

    # ── 5a. Price + MA + BB + Volume chart ──
    fig_price, axes = plt.subplots(
        2, 1, figsize=(14, 8),
        gridspec_kw={'height_ratios': [0.75, 0.25]},
        facecolor='white',
    )
    ax_p, ax_v = axes
    dates = d.index

    ax_p.plot(dates, d['Close'],   color='#1565C0', lw=1.5, label='Close')
    ax_p.plot(dates, d['SMA20'],   color='#FF9800', lw=1.0, ls='--', label='SMA 20')
    ax_p.plot(dates, d['SMA50'],   color='#E53935', lw=1.0, ls='--', label='SMA 50')
    ax_p.plot(dates, d['SMA200'],  color='#6A1B9A', lw=1.2, ls='-',  label='SMA 200')
    ax_p.fill_between(dates, d['BB_U'], d['BB_L'], alpha=0.07, color='#1565C0')
    ax_p.plot(dates, d['BB_U'],    color='#1565C0', lw=0.6, ls=':')
    ax_p.plot(dates, d['BB_L'],    color='#1565C0', lw=0.6, ls=':')

    ax_p.set_facecolor('white')
    ax_p.grid(color='#EEEEEE', lw=0.5)
    ax_p.legend(fontsize=7, loc='upper left')

    title_str = (
        f"{ar(company)} — {ar(L['price_chart'])}"
        if lang == 'ar'
        else f"{company} — {L['price_chart']}"
    )
    ax_p.set_title(title_str, fontsize=11, fontweight='bold',
                   fontproperties=MPL_FONT_PROP if lang == 'ar' else None)

    colors_v = ['#26A69A' if float(d['Close'].iloc[i]) >= float(d['Open'].iloc[i])
                else '#EF5350' for i in range(len(d))]
    ax_v.bar(dates, d['Volume'], color=colors_v, alpha=0.7)
    ax_v.set_facecolor('white')
    ax_v.grid(color='#EEEEEE', lw=0.5)
    vol_label = ar(L['volume']) if lang == 'ar' else L['volume']
    ax_v.set_ylabel(vol_label, fontsize=8,
                    fontproperties=MPL_FONT_PROP if lang == 'ar' else None)
    ax_v.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout()
    price_buf = chart_bytes(fig_price)

    # ── 5b. Ichimoku chart ──
    fig_ichi, ax_i = plt.subplots(figsize=(14, 5), facecolor='white')
    ax_i.plot(dates, d['Close'],   color='#1565C0', lw=1.4, label='Close')
    ax_i.plot(dates, d['Tenkan'],  color='#E53935', lw=0.9, label='Tenkan')
    ax_i.plot(dates, d['Kijun'],   color='#1B5E20', lw=0.9, label='Kijun')

    valid = d['Senkou_A'].notna() & d['Senkou_B'].notna()
    if valid.any():
        ax_i.fill_between(
            dates[valid],
            d['Senkou_A'][valid], d['Senkou_B'][valid],
            where=d['Senkou_A'][valid] >= d['Senkou_B'][valid],
            alpha=0.2, color='#26A69A', label='Cloud +',
        )
        ax_i.fill_between(
            dates[valid],
            d['Senkou_A'][valid], d['Senkou_B'][valid],
            where=d['Senkou_A'][valid] < d['Senkou_B'][valid],
            alpha=0.2, color='#EF5350', label='Cloud -',
        )

    ax_i.set_facecolor('white')
    ax_i.grid(color='#EEEEEE', lw=0.5)
    ax_i.legend(fontsize=7, loc='upper left')
    ichi_title = (
        f"{ar(company)} — {ar(L['ichimoku_chart'])}"
        if lang == 'ar'
        else f"{company} — {L['ichimoku_chart']}"
    )
    ax_i.set_title(ichi_title, fontsize=11, fontweight='bold',
                   fontproperties=MPL_FONT_PROP if lang == 'ar' else None)
    ax_i.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout()
    ichi_buf = chart_bytes(fig_ichi)

    # ── 5c. MACD + RSI chart ──
    fig_mr, (ax_m, ax_r) = plt.subplots(
        2, 1, figsize=(14, 6),
        gridspec_kw={'height_ratios': [0.5, 0.5]},
        facecolor='white',
    )
    ax_m.plot(dates, d['MACD'],     color='#1565C0', lw=1.2, label='MACD')
    ax_m.plot(dates, d['MACD_Sig'], color='#E53935', lw=1.0, label='Signal')
    colors_h = ['#26A69A' if float(v) >= 0 else '#EF5350' for v in d['MACD_H']]
    ax_m.bar(dates, d['MACD_H'], color=colors_h, alpha=0.6)
    ax_m.axhline(0, color='#888888', lw=0.6)
    ax_m.set_facecolor('white')
    ax_m.grid(color='#EEEEEE', lw=0.5)
    ax_m.legend(fontsize=7, loc='upper left')
    ax_m.set_title('MACD', fontsize=10, fontweight='bold')

    ax_r.plot(dates, d['RSI'], color='#6A1B9A', lw=1.2, label='RSI')
    ax_r.axhline(70, color='#E53935', lw=0.8, ls='--')
    ax_r.axhline(30, color='#26A69A', lw=0.8, ls='--')
    ax_r.axhline(50, color='#888888', lw=0.5, ls=':')
    ax_r.fill_between(dates, d['RSI'], 70,
                       where=(d['RSI'] >= 70), alpha=0.15, color='#E53935')
    ax_r.fill_between(dates, d['RSI'], 30,
                       where=(d['RSI'] <= 30), alpha=0.15, color='#26A69A')
    ax_r.set_ylim(0, 100)
    ax_r.set_facecolor('white')
    ax_r.grid(color='#EEEEEE', lw=0.5)
    ax_r.legend(fontsize=7, loc='upper left')
    ax_r.set_title('RSI (14)', fontsize=10, fontweight='bold')
    ax_r.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout()
    macd_rsi_buf = chart_bytes(fig_mr)

    # ── 5d. Drawdown chart ──
    fig_dd, ax_dd = plt.subplots(figsize=(14, 3), facecolor='white')
    ax_dd.fill_between(dd.index, dd.values * 100, 0,
                        alpha=0.6, color='#E53935')
    ax_dd.plot(dd.index, dd.values * 100, color='#B71C1C', lw=1.0)
    ax_dd.set_facecolor('white')
    ax_dd.grid(color='#EEEEEE', lw=0.5)
    dd_title = ar(L['drawdown_chart']) if lang == 'ar' else L['drawdown_chart']
    ax_dd.set_title(dd_title, fontsize=10, fontweight='bold',
                    fontproperties=MPL_FONT_PROP if lang == 'ar' else None)
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    plt.tight_layout()
    dd_buf = chart_bytes(fig_dd)

    # ── 6. Build PDF ───────────────────────────────────────────────
    pdf_buf = BytesIO()
    c_pdf   = pdfcanvas.Canvas(pdf_buf, pagesize=A4)

    def new_page():
        c_pdf.showPage()
        _draw_header(c_pdf, ticker, company, lang)

    def _draw_header(cv, tkr, comp, lg):
        cv.setFillColor(NAVY)
        cv.rect(0, PAGE_H - 22*mm, PAGE_W, 22*mm, fill=1, stroke=0)
        cv.setFillColor(WHITE)
        cv.setFont(AR_FONT_BOLD if lg == 'ar' else 'Helvetica-Bold', 13)
        title_txt = (
            rtl(f"{comp} — {L['title']}")
            if lg == 'ar'
            else f"{comp} — {L['title']}"
        )
        cv.drawCentredString(PAGE_W / 2, PAGE_H - 14*mm, title_txt)

    def _section_header(cv, y, title_txt, lg):
        cv.setFillColor(TEAL)
        cv.rect(MG, y - 1*mm, CW, 8*mm, fill=1, stroke=0)
        cv.setFillColor(WHITE)
        cv.setFont(AR_FONT_BOLD if lg == 'ar' else 'Helvetica-Bold', 10)
        display = rtl(title_txt) if lg == 'ar' else title_txt
        cv.drawCentredString(PAGE_W / 2, y + 1.5*mm, display)
        return y - 12*mm

    def _kv_row(cv, y, label, value, value_color=None, lg='ar'):
        """Draw a key-value row. RTL for Arabic, LTR for English."""
        cv.setFont(AR_FONT if lg == 'ar' else 'Helvetica', 9)
        cv.setFillColor(TXTDARK)

        if lg == 'ar':
            # Label on right, value on left
            cv.drawRightString(PAGE_W - MG - 2*mm, y, rtl(str(label)))
            if value_color:
                cv.setFillColor(value_color)
            cv.drawString(MG + 2*mm, y, str(value))
        else:
            # Label on left, value on right
            cv.drawString(MG + 2*mm, y, str(label))
            if value_color:
                cv.setFillColor(value_color)
            cv.drawRightString(PAGE_W - MG - 2*mm, y, str(value))

        cv.setFillColor(TXTDARK)
        return y - 5.5*mm

    def _two_col_kv(cv, y, left_label, left_val, right_label, right_val,
                    lcolor=None, rcolor=None, lg='ar'):
        """Two key-value pairs side by side."""
        mid = PAGE_W / 2
        cv.setFont(AR_FONT if lg == 'ar' else 'Helvetica', 9)
        cv.setFillColor(TXTDARK)

        if lg == 'ar':
            cv.drawRightString(PAGE_W - MG - 2*mm, y, rtl(str(right_label)))
            cv.setFillColor(rcolor or TXTDARK)
            cv.drawString(mid + 2*mm, y, str(right_val))
            cv.setFillColor(TXTDARK)
            cv.drawRightString(mid - 2*mm, y, rtl(str(left_label)))
            cv.setFillColor(lcolor or TXTDARK)
            cv.drawString(MG + 2*mm, y, str(left_val))
        else:
            cv.drawString(MG + 2*mm, y, str(left_label))
            cv.setFillColor(lcolor or TXTDARK)
            cv.drawString(MG + 40*mm, y, str(left_val))
            cv.setFillColor(TXTDARK)
            cv.drawString(mid + 2*mm, y, str(right_label))
            cv.setFillColor(rcolor or TXTDARK)
            cv.drawString(mid + 40*mm, y, str(right_val))

        cv.setFillColor(TXTDARK)
        return y - 5.5*mm

    # ── Page 1: Header + Company Info + Price ──
    _draw_header(c_pdf, ticker, company, lang)
    y = PAGE_H - 28*mm

    # Subtitle
    c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 9)
    c_pdf.setFillColor(DGRAY)
    sub = (
        rtl(L['subtitle'])
        if lang == 'ar'
        else L['subtitle']
    )
    c_pdf.drawCentredString(PAGE_W / 2, y, sub)
    y -= 6*mm

    # Generated date
    gen_str = (
        f"{ar(L['generated'])}: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        if lang == 'ar'
        else f"{L['generated']}: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 8)
    c_pdf.setFillColor(DGRAY)
    c_pdf.drawCentredString(PAGE_W / 2, y, gen_str)
    y -= 10*mm

    # ── Section: Company info ──
    y = _section_header(c_pdf, y, company if lang == 'en' else company, lang)

    sec_name, ind_name = get_sector_industry(ticker)
    rows_info = [
        (L['sector'],   sec_name or '-'),
        (L['industry'], ind_name or '-'),
        (L['exchange'], info.get('exchange', 'Tadawul')),
        (L['currency'], info.get('currency', 'SAR')),
    ]
    for lbl, val in rows_info:
        y = _kv_row(c_pdf, y, lbl, tx(val), lg=lang)

    y -= 3*mm

    # ── Section: Price Data ──
    section_title = L['price_chart'] if lang == 'en' else 'بيانات السعر'
    y = _section_header(c_pdf, y, section_title, lang)

    prev_close = info.get('previousClose') or info.get('regularMarketPreviousClose') or 0
    change     = price_now - float(prev_close) if prev_close else 0
    change_pct = (change / float(prev_close) * 100) if prev_close else 0
    chg_color  = GREEN if change >= 0 else RED

    price_rows = [
        (L['current_price'], f"{price_now:.2f}",      None),
        (L['prev_close'],    f"{prev_close:.2f}",     None),
        (L['change'],        f"{change:+.2f}",        chg_color),
        (L['change_pct'],    f"{change_pct:+.2f}%",   chg_color),
        (L['open'],          f"{info.get('open', info.get('regularMarketOpen', '-')):.2f}"
                             if info.get('open') else '-',                                    None),
        (L['52w_high'],      f"{info.get('fiftyTwoWeekHigh', '-')}",  None),
        (L['52w_low'],       f"{info.get('fiftyTwoWeekLow',  '-')}",  None),
    ]
    for lbl, val, col in price_rows:
        y = _kv_row(c_pdf, y, lbl, val, value_color=col, lg=lang)
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Fundamentals ──
    fund_title = (
        'البيانات الأساسية' if lang == 'ar'
        else 'Fundamental Data'
    )
    y = _section_header(c_pdf, y, fund_title, lang)

    mktcap_str,  _ = fmt_n(info.get('marketCap'))
    revenue_str, _ = fmt_n(info.get('totalRevenue'))
    ni_str,      _ = fmt_n(info.get('netIncomeToCommon'))
    shares_str,  _ = fmt_n(info.get('sharesOutstanding'))
    cash_str,    _ = fmt_n(info.get('totalCash'))
    debt_str,    _ = fmt_n(info.get('totalDebt'))
    ebitda_str,  _ = fmt_n(info.get('ebitda'))

    pe_display = (
        info.get('trailingPE_display')
        or (f"{info['trailingPE']:.2f}" if info.get('trailingPE') else '-')
    )
    pb_display = f"{info['priceToBook']:.2f}" if info.get('priceToBook') else '-'
    bv_display = f"{info['bookValue']:.2f}"   if info.get('bookValue')   else '-'
    eps_display = info.get('trailingEpsFormatted', '-')

    roe_str, _ = fmt_p(info.get('returnOnEquity'))
    roa_str, _ = fmt_p(info.get('returnOnAssets'))
    gm_str,  _ = fmt_p(info.get('grossMargins'))
    om_str,  _ = fmt_p(info.get('operatingMargins'))
    nm_str,  _ = fmt_p(info.get('profitMargins'))
    div_str, _ = fmt_n(info.get('dividendRate'))
    dy_str,  _ = fmt_p(info.get('dividendYield'))
    pr_str,  _ = fmt_p(info.get('payoutRatio'))
    par_str     = f"{info['parValue']:.2f}" if info.get('parValue') else '-'

    fund_rows = [
        (L['market_cap'],    mktcap_str),
        (L['shares'],        shares_str),
        (L['par_value'],     par_str),
        (L['eps'],           eps_display),
        (L['pe'],            pe_display),
        (L['pb'],            pb_display),
        (L['book_value'],    bv_display),
        (L['revenue'],       revenue_str),
        (L['net_income'],    ni_str),
        (L['ebitda'],        ebitda_str),
        (L['gross_margin'],  gm_str),
        (L['op_margin'],     om_str),
        (L['net_margin'],    nm_str),
        (L['roe'],           roe_str),
        (L['roa'],           roa_str),
        (L['current_ratio'], f"{info['currentRatio']:.2f}"  if info.get('currentRatio')  else '-'),
        (L['quick_ratio'],   f"{info['quickRatio']:.2f}"    if info.get('quickRatio')    else '-'),
        (L['debt_equity'],   f"{info['debtToEquity']:.2f}"  if info.get('debtToEquity')  else '-'),
        (L['total_cash'],    cash_str),
        (L['total_debt'],    debt_str),
        (L['beta'],          f"{info['beta']:.3f}"           if info.get('beta')          else '-'),
        (L['dividend'],      div_str),
        (L['dividend_yield'],dy_str),
        (L['payout_ratio'],  pr_str),
    ]
    for lbl, val in fund_rows:
        y = _kv_row(c_pdf, y, lbl, val, lg=lang)
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Trading volume ──
    vol_title = (
        'بيانات التداول' if lang == 'ar'
        else 'Trading Data'
    )
    y = _section_header(c_pdf, y, vol_title, lang)

    vol_str,    _ = fmt_n(info.get('volume'))
    avgvol_str, _ = fmt_n(info.get('averageVolume'))
    tv_str,     _ = fmt_n(info.get('tradingValue'))
    tc_str,     _ = fmt_n(info.get('tradesCount'))

    vol_rows = [
        (L['volume'],       vol_str),
        (L['avg_volume'],   avgvol_str),
        (L['trading_value'],tv_str),
        (L['trades_count'], tc_str),
    ]
    for lbl, val in vol_rows:
        y = _kv_row(c_pdf, y, lbl, val, lg=lang)
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    # ── Page break before charts ──
    new_page()
    y = PAGE_H - 30*mm

    # ── Section: Price chart ──
    y = _section_header(c_pdf, y, L['price_chart'], lang)
    chart_h = 85*mm
    c_pdf.drawImage(
        ImageReader(price_buf),
        MG, y - chart_h, CW, chart_h,
        preserveAspectRatio=True,
    )
    y -= chart_h + 5*mm
    if y < 30*mm:
        new_page(); y = PAGE_H - 30*mm

    # ── Section: Ichimoku chart ──
    y = _section_header(c_pdf, y, L['ichimoku_chart'], lang)
    ichi_h = 65*mm
    c_pdf.drawImage(
        ImageReader(ichi_buf),
        MG, y - ichi_h, CW, ichi_h,
        preserveAspectRatio=True,
    )
    y -= ichi_h + 5*mm
    if y < 30*mm:
        new_page(); y = PAGE_H - 30*mm

    # ── Section: MACD / RSI chart ──
    y = _section_header(c_pdf, y, L['macd_rsi_chart'], lang)
    mr_h = 65*mm
    c_pdf.drawImage(
        ImageReader(macd_rsi_buf),
        MG, y - mr_h, CW, mr_h,
        preserveAspectRatio=True,
    )
    y -= mr_h + 5*mm
    if y < 30*mm:
        new_page(); y = PAGE_H - 30*mm

    # ── Section: Drawdown chart ──
    y = _section_header(c_pdf, y, L['drawdown_chart'], lang)
    dd_h = 35*mm
    c_pdf.drawImage(
        ImageReader(dd_buf),
        MG, y - dd_h, CW, dd_h,
        preserveAspectRatio=True,
    )
    y -= dd_h + 5*mm

    # ── Page break before performance ──
    new_page()
    y = PAGE_H - 30*mm

    # ── Section: Performance ──
    y = _section_header(c_pdf, y, L['performance'], lang)

    perf_key_map = {
        '1 Day':    L['1day'],
        '1 Week':   L['1week'],
        '1 Month':  L['1month'],
        '3 Months': L['3months'],
        '6 Months': L['6months'],
        '1 Year':   L['1year'],
        'YTD':      L['ytd'],
    }
    for key, val in pers.items():
        lbl_display = perf_key_map.get(key, key)
        val_str     = f"{val:+.2f}%"
        col         = GREEN if val >= 0 else RED
        y = _kv_row(c_pdf, y, lbl_display, val_str, value_color=col, lg=lang)
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Risk ──
    y = _section_header(c_pdf, y, L['risk'], lang)

    risk_key_map = {
        'Daily Volatility':   L['daily_vol'],
        'Annual Volatility':  L['annual_vol'],
        'Sharpe Ratio':       L['sharpe'],
        'Sortino Ratio':      L['sortino'],
        'Max Drawdown':       L['max_dd'],
        'Avg Daily Return':   L['avg_daily_ret'],
        'Best Day':           L['best_day'],
        'Worst Day':          L['worst_day'],
    }
    for key, val in risk.items():
        lbl_display = risk_key_map.get(key, key)
        y = _kv_row(c_pdf, y, lbl_display, str(val), lg=lang)
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Technical Score ──
    score_title = (
        f"{ar(L['score'])} ({score} {ar(L['out_of'])} 20)"
        if lang == 'ar'
        else f"{L['score']} ({score} {L['out_of']} 20)"
    )
    y = _section_header(c_pdf, y, score_title, lang)

    # Recommendation badge
    badge_w = 55*mm
    badge_x = (PAGE_W - badge_w) / 2
    c_pdf.setFillColor(HexColor(rec_color))
    c_pdf.roundRect(badge_x, y - 6*mm, badge_w, 8*mm, 3*mm, fill=1, stroke=0)
    c_pdf.setFillColor(WHITE)
    c_pdf.setFont(AR_FONT_BOLD if lang == 'ar' else 'Helvetica-Bold', 11)
    rec_display = ar(rec_text) if lang == 'ar' else rec_text
    c_pdf.drawCentredString(PAGE_W / 2, y - 2*mm, rec_display)
    y -= 12*mm

    # Score criteria list
    for crit_label, (symbol, _) in criteria.items():
        color = GREEN if symbol == '✓' else RED
        c_pdf.setFillColor(color)
        c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 8)
        display = (
            f"{symbol}  {ar(crit_label)}"
            if lang == 'ar'
            else f"{symbol}  {crit_label}"
        )
        if lang == 'ar':
            c_pdf.drawRightString(PAGE_W - MG - 2*mm, y, display)
        else:
            c_pdf.drawString(MG + 2*mm, y, display)
        y -= 5*mm
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Technical Signals ──
    y = _section_header(c_pdf, y, L['signals'], lang)

    for sig_label, (sig_val, sig_dir) in sig.items():
        col = GREEN if sig_dir > 0 else (RED if sig_dir < 0 else DGRAY)
        c_pdf.setFillColor(TXTDARK)
        c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 8)

        if lang == 'ar':
            c_pdf.drawRightString(PAGE_W - MG - 2*mm, y, ar(str(sig_label)))
            c_pdf.setFillColor(col)
            c_pdf.drawString(MG + 2*mm, y, ar(str(sig_val)))
        else:
            c_pdf.drawString(MG + 2*mm, y, str(sig_label))
            c_pdf.setFillColor(col)
            c_pdf.drawRightString(PAGE_W - MG - 2*mm, y, str(sig_val))

        c_pdf.setFillColor(TXTDARK)
        y -= 5.5*mm
        if y < 30*mm:
            new_page(); y = PAGE_H - 30*mm

    y -= 3*mm

    # ── Section: Candlestick Patterns ──
    if patterns:
        y = _section_header(c_pdf, y, L['candle_patterns'], lang)
        for date_str, name, eng_name, is_bull in patterns:
            if is_bull is True:
                pat_type = L['bullish_pattern']
                col = GREEN
            elif is_bull is False:
                pat_type = L['bearish_pattern']
                col = RED
            else:
                pat_type = L['neutral_pattern']
                col = DGRAY

            c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 8)
            c_pdf.setFillColor(TXTDARK)

            if lang == 'ar':
                # date  |  Arabic name  |  type
                line = f"{date_str}  —  {ar(name)}  —  {ar(pat_type)}"
                c_pdf.drawRightString(PAGE_W - MG - 2*mm, y, line)
            else:
                # date  |  English name  |  type
                line = f"{date_str}  —  {eng_name}  —  {pat_type}"
                c_pdf.drawString(MG + 2*mm, y, line)

            c_pdf.setFillColor(col)
            arrow = '▲' if is_bull else ('▼' if is_bull is False else '●')
            if lang == 'ar':
                c_pdf.drawString(MG + 2*mm, y, arrow)
            else:
                c_pdf.drawRightString(PAGE_W - MG - 2*mm, y, arrow)

            c_pdf.setFillColor(TXTDARK)
            y -= 5.5*mm
            if y < 30*mm:
                new_page(); y = PAGE_H - 30*mm

    # ── Footer disclaimer on last page ──
    c_pdf.setFont(AR_FONT if lang == 'ar' else 'Helvetica', 7)
    c_pdf.setFillColor(DGRAY)
    disclaimer = ar(L['disclaimer']) if lang == 'ar' else L['disclaimer']
    c_pdf.drawCentredString(PAGE_W / 2, 12*mm, disclaimer)

    # ── Finalise PDF ──
    c_pdf.save()
    pdf_buf.seek(0)

    # ── Build Telegram summary text ──
    if lang == 'ar':
        summary = (
            f"📊 *{ar(company)}*\n"
            f"💰 {ar(L['current_price'])}: `{price_now:.2f}`\n"
            f"📈 {ar(L['change'])}: `{change:+.2f}` ({change_pct:+.2f}%)\n"
            f"🏆 {ar(L['score'])}: `{score}/20` — {ar(rec_text)}\n"
            f"📅 {ar(L['generated'])}: `{datetime.now().strftime('%Y-%m-%d')}`"
        )
    else:
        summary = (
            f"📊 *{company}*\n"
            f"💰 {L['current_price']}: `{price_now:.2f}`\n"
            f"📈 {L['change']}: `{change:+.2f}` ({change_pct:+.2f}%)\n"
            f"🏆 {L['score']}: `{score}/20` — {rec_text}\n"
            f"📅 {L['generated']}: `{datetime.now().strftime('%Y-%m-%d')}`"
        )

    return pdf_buf, summary, display_ticker

# ─────────────────────────────────────────────────────────────
# 10. WOLFE WAVE FUNCTIONS
# ─────────────────────────────────────────────────────────────
def find_pivots(df, order=5):
    high=df['High'].values; low=df['Low'].values
    sh=argrelextrema(high,np.greater_equal,order=order)[0]; sl=argrelextrema(low,np.less_equal,order=order)[0]
    pivots=[]
    for i in sh: pivots.append({'bar':int(i),'price':high[i],'type':'H','date':df.index[i]})
    for i in sl: pivots.append({'bar':int(i),'price':low[i],'type':'L','date':df.index[i]})
    pivots.sort(key=lambda x: x['bar']); return pivots


def get_alternating_pivots(pivots):
    if not pivots: return []
    alt=[pivots[0]]
    for p in pivots[1:]:
        if p['type']==alt[-1]['type']:
            if p['type']=='H' and p['price']>alt[-1]['price']: alt[-1]=p
            elif p['type']=='L' and p['price']<alt[-1]['price']: alt[-1]=p
        else: alt.append(p)
    return alt


def line_at(x,x1,y1,x2,y2):
    if x2==x1: return y1
    return y1+(y2-y1)*(x-x1)/(x2-x1)


def resample_ohlc(df, rule):
    return df.resample(rule).agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()


def validate_bullish(p0,p1,p2,p3,p4,p5,tol=0.03):
    v=[p['price'] for p in [p1,p2,p3,p4,p5]]; b=[p['bar'] for p in [p1,p2,p3,p4,p5]]
    if p0['type']!='H': return None
    if not (p1['type']=='L' and p2['type']=='H' and p3['type']=='L' and p4['type']=='H' and p5['type']=='L'): return None
    if p0['price']<=p2['price']: return None
    if v[2]>=v[0] or v[3]>=v[1] or v[3]<=v[0] or v[4]>=v[2]: return None
    s13=(v[2]-v[0])/(b[2]-b[0]) if b[2]!=b[0] else 0; s24=(v[3]-v[1])/(b[3]-b[1]) if b[3]!=b[1] else 0
    if s13>=0 or s24>=0 or s13>=s24: return None
    proj=line_at(b[4],b[0],v[0],b[2],v[2])
    if proj!=0 and (proj-v[4])/abs(proj)<-tol: return None
    return {'direction':'Bullish','points':[p0,p1,p2,p3,p4,p5],'entry_price':v[4],'p5_date':p5['date']}


def validate_bearish(p0,p1,p2,p3,p4,p5,tol=0.03):
    v=[p['price'] for p in [p1,p2,p3,p4,p5]]; b=[p['bar'] for p in [p1,p2,p3,p4,p5]]
    if p0['type']!='L': return None
    if not (p1['type']=='H' and p2['type']=='L' and p3['type']=='H' and p4['type']=='L' and p5['type']=='H'): return None
    if p0['price']>=p2['price']: return None
    if v[2]<=v[0] or v[3]<=v[1] or v[3]>=v[0] or v[4]<=v[2]: return None
    s13=(v[2]-v[0])/(b[2]-b[0]) if b[2]!=b[0] else 0; s24=(v[3]-v[1])/(b[3]-b[1]) if b[3]!=b[1] else 0
    if s13<=0 or s24<=0 or s13>=s24: return None
    proj=line_at(b[4],b[0],v[0],b[2],v[2])
    if proj!=0 and (v[4]-proj)/abs(proj)<-tol: return None
    return {'direction':'Bearish','points':[p0,p1,p2,p3,p4,p5],'entry_price':v[4],'p5_date':p5['date']}


def find_active_wolfe(df, max_bars_since_p5=8):
    n=len(df); best_bull=None; best_bear=None
    for order in [4,5,6,7]:
        piv=get_alternating_pivots(find_pivots(df,order=order))
        if len(piv)<6: continue
        for offset in range(min(4,len(piv)-5)):
            idx=len(piv)-6-offset
            if idx<0: break
            combo=piv[idx:idx+6]
            if n-1-combo[5]['bar']>max_bars_since_p5: continue
            r=validate_bullish(*combo)
            if r and (best_bull is None or combo[5]['bar']>best_bull['points'][5]['bar']): best_bull=r
            r=validate_bearish(*combo)
            if r and (best_bear is None or combo[5]['bar']>best_bear['points'][5]['bar']): best_bear=r
    return [x for x in [best_bull,best_bear] if x]


def plot_wolfe_chart(ticker, df, result, tf_label):
    pts=result['points']; direction=result['direction']; entry=result['entry_price']
    target=result['target_price']; is_bull=direction=='Bullish'
    company=get_name(ticker); ticker_code=ticker.split('.')[0]
    b=[p['bar'] for p in pts]; v=[p['price'] for p in pts]
    last_bar=len(df)-1; last_close=float(df['Close'].iloc[-1])
    pct=((target-entry)/entry)*100
    pad_l=max(0,b[0]-10); pad_r=min(last_bar,b[5]+30)
    df_z=df.iloc[pad_l:pad_r+1].copy(); off=pad_l; zb=[x-off for x in b]; n_z=len(df_z)
    C_W='#0D47A1' if is_bull else '#B71C1C'; C_T='#2E7D32' if is_bull else '#C62828'
    C_24='#E65100'; C_E='#6A1B9A'; C_A='#00695C' if is_bull else '#880E4F'; C_P0='#FF6F00'
    mc=mpf.make_marketcolors(up='#26A69A',down='#EF5350',edge='inherit',wick='inherit')
    sty=mpf.make_mpf_style(marketcolors=mc,gridcolor='#EEEEEE',gridstyle='-',facecolor='#FAFBFC',y_on_right=False,rc={'font.size':10,'grid.alpha':0.2})
    fig,axes=mpf.plot(df_z,type='candle',style=sty,figsize=(16,8),returnfig=True,volume=False)
    ax=axes[0]; fig.subplots_adjust(left=0.04,right=0.96,top=0.92,bottom=0.06)
    ax.plot(zb,v,color=C_W,lw=2.5,zorder=6,alpha=0.8); ax.scatter(zb,v,s=120,c='white',edgecolors=C_W,linewidths=2.5,zorder=7)
    ax.scatter([zb[0]],[v[0]],s=160,c='white',edgecolors=C_P0,linewidths=3,zorder=8)
    ext=zb[5]+8
    ax.plot([zb[1],ext],[v[1],line_at(ext+off,b[1],v[1],b[3],v[3])],color=C_W,lw=1.0,ls='--',alpha=0.3)
    ax.plot([zb[2],ext],[v[2],line_at(ext+off,b[2],v[2],b[4],v[4])],color=C_24,lw=1.0,ls='--',alpha=0.3)
    fx=np.arange(zb[1],zb[5]+1); f1=[line_at(x+off,b[1],v[1],b[3],v[3]) for x in fx]; f2=[line_at(x+off,b[2],v[2],b[4],v[4]) for x in fx]
    ax.fill_between(fx,f1,f2,alpha=0.04,color=C_W)
    tgt_end_zb=n_z+5
    ax.plot([zb[1],tgt_end_zb],[v[1],line_at(tgt_end_zb+off,b[1],v[1],b[4],v[4])],color=C_T,lw=3.0,ls='-.',alpha=0.85,zorder=5)
    z_last=min(last_bar-off,n_z-1)
    ax.plot(z_last,target,marker='D',ms=14,color=C_T,markeredgecolor='white',markeredgewidth=2,zorder=9)
    ax.axhline(y=target,color=C_T,lw=0.6,ls=':',alpha=0.25); ax.axhline(y=entry,color=C_E,lw=0.6,ls=':',alpha=0.25)
    arrow_land_zb=min(zb[5]+max(4,(z_last-zb[5])//2),n_z+3); arrow_land_price=line_at(arrow_land_zb+off,b[1],v[1],b[4],v[4])
    ax.annotate('',xy=(arrow_land_zb,arrow_land_price),xytext=(zb[5],entry),arrowprops=dict(arrowstyle='-|>',color=C_A,lw=3.0,mutation_scale=22,connectionstyle='arc3,rad=0.15' if is_bull else 'arc3,rad=-0.15'),zorder=8)
    price_range=max(v)-min(v); label_offset=price_range*0.08
    pct_y=arrow_land_price+label_offset if is_bull else arrow_land_price-label_offset
    ax.text(arrow_land_zb,pct_y,f'{pct:+.1f}%',fontsize=13,fontweight='bold',color=C_A,ha='center',va='bottom' if is_bull else 'top',fontfamily=ARABIC_FONT,bbox=dict(boxstyle='round,pad=0.3',fc='white',ec=C_A,alpha=0.9,lw=0.8),zorder=10)
    for i in range(6):
        is_low=pts[i]['type']=='L'; dt_str=pts[i]['date'].strftime('%b %d'); label_color=C_P0 if i==0 else C_W
        ax.annotate(f'P{i}  {v[i]:.2f}\n{dt_str}',xy=(zb[i],v[i]),xytext=(0,-28 if is_low else 28),textcoords='offset points',ha='center',va='top' if is_low else 'bottom',fontsize=8.5,fontweight='bold',color=label_color,bbox=dict(boxstyle='round,pad=0.3',fc='white',ec=label_color,alpha=0.9,lw=0.6),arrowprops=dict(arrowstyle='-',color=label_color,lw=0.6))
    emoji='📈' if is_bull else '📉'; direction_ar=ar('ولفي صاعد') if is_bull else ar('ولفي هابط')
    ax.set_title(f'{emoji}  {ticker_code}  |  {ar(company)}  |  {direction_ar}  |  {ar(tf_label)}',fontsize=15,fontweight='bold',pad=16,color='#212121',fontfamily=ARABIC_FONT)
    ax.set_ylabel('')
    bc='#E8F5E9' if is_bull else '#FFEBEE'; bt='#2E7D32' if is_bull else '#C62828'
    info_lines=[f"  {ar(company)}",f"  {'─'*24}",f"  {last_close:.2f}        :  {ar('الإغلاق')}",f"  {entry:.2f}        :  {ar('الموجة 5')}",f"  {target:.2f}       :  {ar('4 ← 1')}",f"  {pct:+.1f}%        :  {ar('النسبة')}",f"  {ar(tf_label)}     :  {ar('الفاصل')}"]
    ax.text(0.01,0.03,'\n'.join(info_lines),transform=ax.transAxes,fontsize=10,fontweight='bold',color=bt,fontfamily=ARABIC_FONT,verticalalignment='bottom',horizontalalignment='left',bbox=dict(boxstyle='round,pad=0.6',facecolor=bc,edgecolor=bt,alpha=0.92,lw=1.2),zorder=10)
    plt.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=150,bbox_inches='tight'); plt.close(fig); buf.seek(0); return buf


def process_ticker(ticker, period, interval, resample_rule=None):
    try:
        df=yf.Ticker(ticker).history(period=period,interval=interval)
        if df is None or len(df)<30: return ticker,[],None
        if resample_rule: df=resample_ohlc(df,resample_rule)
        if len(df)<30: return ticker,[],None
        found=find_active_wolfe(df,max_bars_since_p5=8); last_bar=len(df)-1
        for r in found:
            b1=r['points'][1]['bar']; v1=r['points'][1]['price']; b4=r['points'][4]['bar']; v4=r['points'][4]['price']
            r['target_price']=round(line_at(last_bar,b1,v1,b4,v4),2); r['last_close']=round(float(df['Close'].iloc[-1]),2)
        return ticker,found,df
    except Exception: return ticker,[],None


def scan_tickers(tickers, period, interval, resample_rule=None, max_workers=15):
    all_res={}; ohlc={}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs={pool.submit(process_ticker,t,period,interval,resample_rule):t for t in tickers}
        for f in as_completed(futs):
            tk,found,df=f.result()
            if found: all_res[tk]=found; ohlc[tk]=df
    return all_res,ohlc

# ─────────────────────────────────────────────────────────────
# 11. TICKERS & TIMEFRAME MAP
# ─────────────────────────────────────────────────────────────
TADAWUL_TICKERS = [
    '^TASI.SR','1010.SR','1020.SR','1030.SR','1050.SR','1060.SR','1080.SR','1111.SR','1120.SR',
    '1140.SR','1150.SR','1180.SR','1182.SR','1183.SR','1201.SR','1202.SR','1210.SR',
    '1211.SR','1212.SR','1213.SR','1214.SR','1301.SR','1302.SR','1303.SR','1304.SR',
    '1320.SR','1321.SR','1322.SR','1323.SR','1810.SR','1820.SR','1830.SR','1831.SR',
    '1832.SR','1833.SR','1834.SR','1835.SR','2001.SR','2010.SR','2020.SR','2030.SR',
    '2040.SR','2050.SR','2060.SR','2070.SR','2080.SR','2081.SR','2082.SR','2083.SR',
    '2084.SR','2090.SR','2100.SR','2110.SR','2120.SR','2130.SR','2140.SR','2150.SR',
    '2160.SR','2170.SR','2180.SR','2190.SR','2200.SR','2210.SR','2220.SR','2222.SR',
    '2223.SR','2230.SR','2240.SR','2250.SR','2270.SR','2280.SR','2281.SR','2282.SR',
    '2283.SR','2284.SR','2285.SR','2286.SR','2287.SR','2288.SR','2290.SR','2300.SR',
    '2310.SR','2320.SR','2330.SR','2340.SR','2350.SR','2360.SR','2370.SR','2380.SR',
    '2381.SR','2382.SR','3002.SR','3003.SR','3004.SR','3005.SR','3007.SR','3008.SR',
    '3010.SR','3020.SR','3030.SR','3040.SR','3050.SR','3060.SR','3080.SR','3090.SR',
    '3091.SR','3092.SR','4001.SR','4002.SR','4003.SR','4004.SR','4005.SR','4006.SR',
    '4007.SR','4008.SR','4009.SR','4011.SR','4012.SR','4013.SR','4014.SR','4015.SR',
    '4016.SR','4017.SR','4018.SR','4019.SR','4020.SR','4021.SR','4030.SR','4031.SR',
    '4040.SR','4050.SR','4051.SR','4061.SR','4070.SR','4071.SR','4072.SR','4080.SR',
    '4081.SR','4082.SR','4083.SR','4084.SR','4090.SR','4100.SR','4110.SR','4130.SR',
    '4140.SR','4141.SR','4142.SR','4143.SR','4144.SR','4145.SR','4146.SR','4147.SR',
    '4148.SR','4150.SR','4160.SR','4161.SR','4162.SR','4163.SR','4164.SR','4165.SR',
    '4170.SR','4180.SR','4190.SR','4191.SR','4192.SR','4193.SR','4194.SR','4200.SR',
    '4210.SR','4220.SR','4230.SR','4240.SR','4250.SR','4260.SR','4261.SR','4262.SR',
    '4263.SR','4264.SR','4265.SR','4270.SR','4280.SR','4290.SR','4291.SR','4292.SR',
    '4300.SR','4310.SR','4320.SR','4321.SR','4322.SR','4323.SR','4324.SR','4325.SR',
    '4326.SR','4327.SR','4330.SR','4331.SR','4332.SR','4333.SR','4334.SR','4335.SR',
    '4336.SR','4337.SR','4338.SR','4339.SR','4340.SR','4342.SR','4344.SR','4345.SR',
    '4346.SR','4347.SR','4348.SR','4349.SR','4350.SR','5110.SR','6001.SR','6002.SR',
    '6004.SR','6010.SR','6012.SR','6013.SR','6014.SR','6015.SR','6016.SR','6017.SR',
    '6018.SR','6019.SR','6020.SR','6040.SR','6050.SR','6060.SR','6070.SR','6090.SR',
    '7010.SR','7020.SR','7030.SR','7040.SR','7200.SR','7201.SR','7202.SR','7203.SR',
    '7204.SR','7211.SR','8010.SR','8012.SR','8020.SR','8030.SR','8040.SR','8050.SR',
    '8060.SR','8070.SR','8100.SR','8120.SR','8150.SR','8160.SR','8170.SR','8180.SR',
    '8190.SR','8200.SR','8210.SR','8230.SR','8240.SR','8250.SR','8260.SR','8270.SR',
    '8280.SR','8300.SR','8310.SR','8311.SR','8313.SR',
]

TF_MAP = {
    '30m': ('30 دقيقة', '30m',  '60d', None),
    '1h':  ('1 ساعة',   '60m',  '60d', None),
    '2h':  ('2 ساعة',   '60m',  '60d', '2h'),
    '4h':  ('4 ساعات',  '60m',  '60d', '4h'),
    '1d':  ('يومي',     '1d',   '1y',  None),
    '1w':  ('أسبوعي',   '1wk',  '5y',  None),
}

# ─────────────────────────────────────────────────────────────
# 4–11. ALL INDICATOR / WOLFE / PDF SECTIONS FROM bot.py
# ─────────────────────────────────────────────────────────────
# ... (PASTE SECTIONS 4 through 11 + TF_MAP FROM bot.py HERE — UNCHANGED) ...
# This includes: find_pivots, get_alternating_pivots, line_at,
# validate_bullish, validate_bearish, find_active_wolfe,
# plot_wolfe_chart, scan_tickers, _build_report_sync,
# TADAWUL_TICKERS, TF_MAP, _executor, etc.

# ═══════════════════════════════════════════════════════════════════
# 11b. محرك القوة الرقمية الثلاثية
# ═══════════════════════════════════════════════════════════════════
_QR_BODY_AVG_WINDOW  = 7
_QR_MIN_BODY_MULT    = 1
_QR_BODY_PCT_THRESH  = 0.70
_QR_CHART_CANDLES    = 30
_QR_EXCHANGE_DEFAULT = "TADAWUL"
_QR_TIMEFRAMES = {
    'monthly': {'label': 'شهري',   'interval': None, 'n_bars': 120},
    'weekly':  {'label': 'أسبوعي', 'interval': None, 'n_bars': 200},
    'daily':   {'label': 'يومي',   'interval': None, 'n_bars': 150},
}

def _qr_init_intervals():
    if not QR_AVAILABLE:
        return
    _QR_TIMEFRAMES['monthly']['interval'] = TvInterval.in_monthly
    _QR_TIMEFRAMES['weekly']['interval']  = TvInterval.in_weekly
    _QR_TIMEFRAMES['daily']['interval']   = TvInterval.in_daily

if QR_AVAILABLE:
    _qr_init_intervals()

def _qr_fetch(tv, sym, ex, intv, nb):
    try:
        df = tv.get_hist(symbol=sym, exchange=ex, interval=intv, n_bars=nb)
        if df is None or df.empty:
            return None
        df.index = pd.to_datetime(df.index)
        df.columns = [c.capitalize() for c in df.columns]
        keep = [c for c in ['Open','High','Low','Close','Volume'] if c in df.columns]
        df = df[keep].dropna()
        if 'Volume' not in df.columns:
            df['Volume'] = 0
        return df.sort_index(ascending=True)
    except Exception:
        return None

def _qr_find_bearish_current(df):
    d = df.copy().reset_index()
    dc = d.columns[0]
    d['body'] = (d['Open'] - d['Close']).abs()
    for i in range(len(d) - 2, _QR_BODY_AVG_WINDOW, -1):
        avg = d['body'].iloc[i - _QR_BODY_AVG_WINDOW:i].mean()
        if avg == 0:
            continue
        r = d.iloc[i]
        if float(r['Close']) < float(r['Open']) and float(r['body']) > avg * _QR_MIN_BODY_MULT:
            return {
                'date': str(r[dc])[:10],
                'open':  round(float(r['Open']),  4),
                'high':  round(float(r['High']),  4),
                'low':   round(float(r['Low']),   4),
                'close': round(float(r['Close']), 4),
                'body_ratio': round(float(r['body']) / avg, 2),
                'idx': i
            }
    return None

def _qr_find_bearish_body75(df):
    d = df.copy().reset_index()
    dc = d.columns[0]
    for i in range(len(d) - 2, 0, -1):
        r = d.iloc[i]
        o, h, l, c = float(r['Open']), float(r['High']), float(r['Low']), float(r['Close'])
        if c >= o:
            continue
        tr = h - l
        if tr == 0:
            continue
        bp = (o - c) / tr
        if bp > _QR_BODY_PCT_THRESH:
            return {
                'date': str(r[dc])[:10],
                'open':  round(o, 4), 'high': round(h, 4),
                'low':   round(l, 4), 'close': round(c, 4),
                'body_ratio': round(bp * 100, 1),
                'idx': i
            }
    return None

def _qr_fib_targets(candle):
    lo, hi = candle['low'], candle['high']
    rng = hi - lo
    return {200: round(lo + 2*rng, 4), 300: round(lo + 3*rng, 4), 400: round(lo + 4*rng, 4)}

def _qr_find_abd(df, ci, f400, method):
    dr = df.copy().reset_index()
    dc = dr.columns[0]
    dr['body'] = (dr['Open'] - dr['Close']).abs()
    for i in range(ci + 1, len(dr)):
        r = dr.iloc[i]
        o, h, l, c = float(r['Open']), float(r['High']), float(r['Low']), float(r['Close'])
        if c <= o or h <= f400:
            continue
        if method == 1:
            if i <= _QR_BODY_AVG_WINDOW:
                continue
            avg = dr['body'].iloc[i - _QR_BODY_AVG_WINDOW:i].mean()
            if avg == 0 or float(r['body']) <= avg * _QR_MIN_BODY_MULT:
                continue
            br = round(float(r['body']) / avg, 2)
        else:
            tr = h - l
            if tr == 0:
                continue
            bp = (c - o) / tr
            if bp <= _QR_BODY_PCT_THRESH:
                continue
            br = round(bp * 100, 1)
        return {
            'date': str(r[dc])[:10],
            'open':  round(o, 4), 'high': round(h, 4),
            'low':   round(l, 4), 'close': round(c, 4),
            'body_ratio': br,
            'idx': i
        }
    return None

def _qr_ar(text: str) -> str:
    """Reshape + bidi-reorder for Arabic in matplotlib (returns display string)."""
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return str(text)


def _qr_build_chart_buf(sym, label, df, candle, fibs, method, abd):
    dp = df.tail(_QR_CHART_CANDLES).copy().reset_index()
    dc = dp.columns[0]
    xl = dp[dc].astype(str).str[:10].tolist()
    n  = len(xl)

    # ── Map candle index into the visible dp window ──
    total_len  = len(df)
    tail_start = total_len - _QR_CHART_CANDLES
    ci_dp      = candle['idx'] - tail_start
    ci_dp      = max(0, min(ci_dp, n - 1))

    # ── Line / label geometry ──
    LINE_EXTRA = 3
    LINE_END   = n - 1 + LINE_EXTRA

    if abd:
        LABEL_OFF   = 9
        FIB_ALPHA   = 0.15
        HL_ALPHA    = 0.15
        HL_LW_SCALE = 0.6
    else:
        LABEL_OFF   = 3
        FIB_ALPHA   = 0.85
        HL_ALPHA    = 1.0
        HL_LW_SCALE = 1.0

    LABEL_X = LINE_END + LABEL_OFF

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 6),
        gridspec_kw={'height_ratios': [0.78, 0.22]}, sharex=True
    )
    fig.patch.set_facecolor('#FFFFFF')
    ax1.set_facecolor('#FFFFFF')
    ax2.set_facecolor('#FFFFFF')
    ax1.grid(False)
    ax2.grid(False)

    for i in range(n):
        o = float(dp['Open'].iloc[i]); h = float(dp['High'].iloc[i])
        l = float(dp['Low'].iloc[i]);  c = float(dp['Close'].iloc[i])
        clr = '#00C853' if c >= o else '#FF1744'
        ax1.plot([i, i], [l, h], color=clr, lw=1)
        ax1.bar(i, abs(c - o), bottom=min(o, c), color=clr, width=0.6)
    for i in range(n):
        o = float(dp['Open'].iloc[i]); c = float(dp['Close'].iloc[i])
        v = float(dp['Volume'].iloc[i])
        ax2.bar(i, v, color='#00C853' if c >= o else '#FF1744', alpha=0.5, width=0.6)

    # ── Fibonacci extension lines ──
    fib_styles = {
        200: ('#1565C0', '--', '200%'),
        300: ('#6A1B9A', '-.', '300%'),
        400: ('#2E7D32', ':',  '400%'),
    }
    for r, p in fibs.items():
        fc, fs, fl = fib_styles[r]
        ax1.plot([ci_dp, LINE_END], [p, p], color=fc, lw=1.2, ls=fs, alpha=FIB_ALPHA)
        lbl_color = fc if not abd else '#AAAAAA'
        ax1.text(LABEL_X, p, f'{fl} {p}', color=lbl_color, fontsize=7.5,
                 va='center', alpha=1.0)

    # ── H / L lines of the signal candle ──
    ax1.plot([ci_dp, LINE_END], [candle['high'], candle['high']],
             color='#D50000', lw=2 * HL_LW_SCALE, ls='-', alpha=HL_ALPHA)
    ax1.plot([ci_dp, LINE_END], [candle['low'],  candle['low']],
             color='#FF6D00', lw=1.5 * HL_LW_SCALE, ls='-', alpha=HL_ALPHA)
    hl_txt_color = '#D50000' if not abd else '#BBBBBB'
    ll_txt_color = '#FF6D00' if not abd else '#BBBBBB'
    ax1.text(LABEL_X, candle['high'], f'H {candle["high"]}',
             color=hl_txt_color, fontsize=7.5, va='center')
    ax1.text(LABEL_X, candle['low'],  f'L {candle["low"]}',
             color=ll_txt_color, fontsize=7.5, va='center')

    # ── ABD line ──
    if abd:
        abd_ci = abd['idx'] - tail_start
        abd_ci = max(0, min(abd_ci, n - 1))
        ax1.plot([abd_ci, LINE_END], [abd['low'], abd['low']],
                 color='#00C853', lw=2.5, ls='-', alpha=1.0)
        abd_label_x = LINE_END + 3
        ax1.text(abd_label_x, abd['low'], f'ABC {abd["low"]}',
                 color='#00C853', fontsize=8, fontweight='bold', va='center')

    step = max(1, n // 10)
    ax2.set_xticks(range(0, n, step))
    ax2.set_xticklabels([xl[i] for i in range(0, n, step)], rotation=45, fontsize=7)

    label_margin = LABEL_OFF + max(20, int(n * 0.20))
    ax1.set_xlim(-1, n + label_margin)
    ax2.set_xlim(-1, n + label_margin)

    # ── Title ──
    method_lbl = t('qr_chart_title_strict', lang) if method == 1 else t('qr_chart_title_normal', lang)
    abd_tag    = t('qr_chart_abc', lang) if abd else ''
    title_raw  = f'{sym} — {label} | {"القوة الرقمية الثلاثية" if lang == "ar" else "Triple Digital Power"} | {method_lbl}{abd_tag}'
    ax1.set_title(
        _qr_ar(title_raw) if lang == 'ar' else title_raw,
        fontsize=12, color='#1a1a2e', pad=6,
        fontproperties=MPL_FONT_PROP,
    )
    #ax1.set_ylabel(_qr_ar('السعر'), fontsize=9, fontproperties=MPL_FONT_PROP)
    #ax2.set_ylabel(_qr_ar('الحجم'), fontsize=8, fontproperties=MPL_FONT_PROP)
    price_lbl  = t('qr_price_label',  lang)
    volume_lbl = t('qr_volume_label', lang)
    ax1.set_ylabel(_qr_ar(price_lbl)  if lang == 'ar' else price_lbl,  fontsize=9, fontproperties=MPL_FONT_PROP)
    ax2.set_ylabel(_qr_ar(volume_lbl) if lang == 'ar' else volume_lbl, fontsize=8, fontproperties=MPL_FONT_PROP)
    for spine in ax1.spines.values():
        spine.set_edgecolor('#DDDDDD')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#DDDDDD')

    plt.tight_layout(rect=[0, 0, 0.86, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


# ═══════════════════════════════════════════════════════════════════
# NEW: Smart price-vs-level classifier for each timeframe
# ═══════════════════════════════════════════════════════════════════
def _qr_classify_price_vs_level(df, signal_candle):
    """
    Compare the LATEST bar's close & high against the signal candle's high.
    Returns one of three states:
        'above'      — close > signal high  (positive / bullish)
        'broke_back' — high > signal high BUT close < signal high (broke it then fell back)
        'below'      — close < signal high AND high < signal high (still under pressure)
    """
    last_row   = df.iloc[-1]
    cur_close  = float(last_row['Close'])
    cur_high   = float(last_row['High'])
    level      = signal_candle['high']

    if cur_close > level:
        return 'above'
    elif cur_high > level and cur_close <= level:
        return 'broke_back'
    else:
        return 'below'


def _qr_build_summary_panel(img_w, results, sym, stock_name, tf_dataframes=None):
    """
    Bottom summary panel rendered via matplotlib.
    Now accepts tf_dataframes dict {'monthly': df, 'weekly': df, 'daily': df}
    so it can compare the current price against signal levels.
    """
    DPI = 100
    fig_w_in = img_w / DPI

    m = results.get('monthly')
    w = results.get('weekly')
    d = results.get('daily')

    # ── Classify each timeframe against current price ──
    tf_states = {}
    if tf_dataframes:
        for tf_key, candle in [('monthly', m), ('weekly', w), ('daily', d)]:
            if candle and tf_key in tf_dataframes and tf_dataframes[tf_key] is not None:
                tf_states[tf_key] = _qr_classify_price_vs_level(
                    tf_dataframes[tf_key], candle
                )

    report_date = datetime.now().strftime('%Y-%m-%d')

    lines = []  # (text, color, fontsize, weight)

    lines.append((
        t('panel_title', lang, name=stock_name, sym=sym),
        '#1a1a2e', 15, 'bold'
    ))

    all_states = list(tf_states.values())
    if all(s == 'above' for s in all_states) and all_states:
        headline       = t('panel_all_above',  lang)
        headline_color = '#00C853'
    elif any(s == 'above' for s in all_states):
        headline       = t('panel_some_above', lang)
        headline_color = '#B8860B'
    elif any(s == 'broke_back' for s in all_states):
        headline       = t('panel_broke_back', lang)
        headline_color = '#FF6D00'
    else:
        headline       = t('panel_all_below',  lang)
        headline_color = '#555555'

    lines.append((headline, headline_color, 12, 'normal'))

    tf_config = [
        ('monthly', m, '#CC2200'),
        ('weekly',  w, '#B8860B'),
        ('daily',   d, '#1a7a5e'),
    ]

    for tf_key, candle, color in tf_config:
        if not candle:
            continue
        state = tf_states.get(tf_key, 'below')
        h_val = candle['high']
        state_key = f'panel_{tf_key}_{state if state != "broke_back" else "broke"}'
        status_text = t(state_key, lang, h=h_val)
        line_color  = '#00C853' if state == 'above' else ('#FF6D00' if state == 'broke_back' else color)
        lines.append((status_text, line_color, 12, 'normal'))

    # ── Smart summary sentence ──
    parts = []

    d_state = tf_states.get('daily')
    if d:
        key = ('panel_part_daily_above'  if d_state == 'above'
               else 'panel_part_daily_broke' if d_state == 'broke_back'
               else 'panel_part_daily_below')
        parts.append(t(key, lang, h=d['high']))

    w_state = tf_states.get('weekly')
    if w:
        key = ('panel_part_weekly_above'  if w_state == 'above'
               else 'panel_part_weekly_broke' if w_state == 'broke_back'
               else 'panel_part_weekly_below')
        parts.append(t(key, lang, h=w['high']))

    m_state = tf_states.get('monthly')
    if m:
        key = ('panel_part_monthly_above'  if m_state == 'above'
               else 'panel_part_monthly_broke' if m_state == 'broke_back'
               else 'panel_part_monthly_below')
        parts.append(t(key, lang, h=m['high']))

    if parts:
        joined = (' و'.join(parts) if lang == 'ar' else ' and '.join(parts))
        if all(s == 'above' for s in all_states) and all_states:
            summary_txt = t('panel_summary_positive',  lang, parts=joined)
        elif any(s == 'above' for s in all_states):
            summary_txt = t('panel_summary_improving', lang, parts=joined)
        else:
            summary_txt = t('panel_summary_pressure',  lang, parts=joined)
        lines.append((summary_txt, '#CC2200', 12, 'bold'))

    report_date = datetime.now().strftime('%Y-%m-%d')
    lines.append((
        t('panel_disclaimer', lang, date=report_date),
        '#999999', 10, 'normal'
    ))
#########################
    # ── Dynamic figure height ──
    n_lines = len(lines)
    fig_h_in = max(2.5, n_lines * 0.42 + 0.6)

    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=DPI)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.axis('off')

    fig.add_artist(plt.Line2D(
        [0, 1], [1, 1], transform=fig.transFigure,
        color='#CC2200', linewidth=6, solid_capstyle='butt'
    ))
    fig.add_artist(plt.Line2D(
        [0, 1], [0, 0], transform=fig.transFigure,
        color='#CC2200', linewidth=6, solid_capstyle='butt'
    ))

    fp_regular = MPL_FONT_PROP
    fp_bold    = MPL_FONT_PROP_BOLD

    total = n_lines
    # if lang == 'ar': use ar(txt) else use txt directly
    for i, (txt, color, fs, weight) in enumerate(lines):
        y_pos = 1.0 - (i + 0.7) / total
        fp    = fp_bold if (weight == 'bold' and fp_bold) else (fp_regular or None)
        display_txt = ar(txt) if lang == 'ar' else txt
        kwargs = dict(
            transform=ax.transAxes, fontsize=fs, color=color,
            ha='right' if lang == 'ar' else 'left',
            va='center', wrap=False,
        )
        if fp:
            kwargs['fontproperties'] = fp
        x_pos = 0.97 if lang == 'ar' else 0.03
        ax.text(x_pos, y_pos, display_txt, **kwargs)

    plt.tight_layout(pad=0.2)

    buf = io.BytesIO()
    fig.savefig(buf, format='PNG', dpi=DPI, bbox_inches='tight',
                facecolor='#FFFFFF')
    plt.close(fig)
    buf.seek(0)

    panel_img = PILImage.open(buf).copy()

    if panel_img.width != img_w:
        panel_img = panel_img.resize(
            (img_w, panel_img.height), PILImage.LANCZOS
        )

    return panel_img

def _qr_build_combined_image(chart_bufs, results, sym, stock_name, tf_dataframes=None, lang='ar'):
    images = []
    for buf in chart_bufs:
        buf.seek(0)
        images.append(PILImage.open(buf).copy())
    if not images:
        return None
    img_w   = images[0].width
    panel   = _qr_build_summary_panel(img_w, results, sym, stock_name, tf_dataframes, lang=lang)
    sep_h    = 4
    sep_cls  = ['#D50000', '#B8860B', '#1a7a5e']
    total_h  = sum(img.height for img in images) + sep_h * len(images) + panel.height + sep_h
    combined = PILImage.new('RGB', (img_w, total_h), '#FFFFFF')
    yo = 0
    for idx, img in enumerate(images):
        combined.paste(img, (0, yo)); yo += img.height
        PILDraw.Draw(combined).rectangle(
            [0, yo, img_w, yo + sep_h],
            fill=sep_cls[idx] if idx < len(sep_cls) else '#CCCCCC'
        )
        yo += sep_h
    combined.paste(panel, (0, yo))
    out = io.BytesIO()
    combined.save(out, 'PNG', quality=92)
    out.seek(0)
    return out

def _qr_analyze_sync(symbol_raw, method=1, lang='ar'):
    if not QR_AVAILABLE:
        raise ValueError("❌ مكتبات tvDatafeed أو Pillow غير مثبتة على الخادم." if lang == 'ar'
                         else "❌ tvDatafeed or Pillow libraries are not installed.")
    ticker = find_ticker(symbol_raw)
    if ticker is None:
        msg = f"❌ لم يتم التعرف على الرمز: {symbol_raw}" if lang == 'ar' else f"❌ Symbol not recognised: {symbol_raw}"
        raise ValueError(msg)

    tv_sym     = ticker.replace('.SR', '').lstrip('^')
    stock_name = get_name(ticker)
    exchange   = _QR_EXCHANGE_DEFAULT
    tv         = TvDatafeed()
    results       = {}
    chart_bufs    = []
    tf_dataframes = {}

    # Use translated timeframe labels
    tf_label_map = {
        'monthly': t('qr_tf_monthly', lang),
        'weekly':  t('qr_tf_weekly',  lang),
        'daily':   t('qr_tf_daily',   lang),
    }

    for tf in ['monthly', 'weekly', 'daily']:
        cfg    = _QR_TIMEFRAMES[tf]
        df     = _qr_fetch(tv, tv_sym, exchange, cfg['interval'], cfg['n_bars'])
        if df is None or len(df) < _QR_BODY_AVG_WINDOW + 5:
            continue
        candle = _qr_find_bearish_current(df) if method == 1 else _qr_find_bearish_body75(df)
        if candle is None:
            continue
        fibs              = _qr_fib_targets(candle)
        results[tf]       = candle
        tf_dataframes[tf] = df
        abd               = _qr_find_abd(df, candle['idx'], fibs[400], method)
        chart_bufs.append(
            _qr_build_chart_buf(
                tv_sym, tf_label_map[tf], df, candle, fibs, method, abd, lang=lang
            )
        )

    if not results:
        msg = (f"❌ لم يُعثر على شمعة بيعية لـ {stock_name} في أي إطار زمني."
               if lang == 'ar'
               else f"❌ No bearish candle found for {stock_name} on any timeframe.")
        raise ValueError(msg)

    combined_buf = _qr_build_combined_image(
        chart_bufs, results, tv_sym, stock_name, tf_dataframes, lang=lang
    )
    if combined_buf is None:
        raise ValueError("❌ فشل إنشاء الصورة المجمّعة." if lang == 'ar'
                         else "❌ Failed to create combined image.")

    m = results.get('monthly')
    w = results.get('weekly')
    d = results.get('daily')

    # ── Build text summary in correct language ──
    lines = [t('qr_analysis_title', lang, name=stock_name)]

    tf_states = {}
    for tf_key, candle in [('monthly', m), ('weekly', w), ('daily', d)]:
        if candle and tf_key in tf_dataframes and tf_dataframes[tf_key] is not None:
            tf_states[tf_key] = _qr_classify_price_vs_level(tf_dataframes[tf_key], candle)

    if m:
        state = tf_states.get('monthly', 'below')
        key   = f'qr_monthly_{state}'
        lines.append(t(key, lang, h=m['high']))

    if w:
        state = tf_states.get('weekly', 'below')
        key   = f'qr_weekly_{state}'
        lines.append(t(key, lang, h=w['high']))

    if d:
        state = tf_states.get('daily', 'below')
        key   = f'qr_daily_{state}'
        lines.append(t(key, lang, h=d['high']))

    lines.append(t('qr_disclaimer', lang))
    summary = "\n".join(lines)
    return combined_buf, summary, tv_sym

##########################################################################
# ─────────────────────────────────────────────────────────────
# TF_MAP — now stores both AR and EN labels
# ─────────────────────────────────────────────────────────────
TF_MAP = {
    '30m': {'ar': '30 دقيقة', 'en': '30 Min',   'interval': '30m',  'period': '60d', 'resample': None},
    '1h':  {'ar': '1 ساعة',   'en': '1 Hour',   'interval': '60m',  'period': '60d', 'resample': None},
    '2h':  {'ar': '2 ساعة',   'en': '2 Hours',  'interval': '60m',  'period': '60d', 'resample': '2h'},
    '4h':  {'ar': '4 ساعات',  'en': '4 Hours',  'interval': '60m',  'period': '60d', 'resample': '4h'},
    '1d':  {'ar': 'يومي',     'en': 'Daily',    'interval': '1d',   'period': '1y',  'resample': None},
    '1w':  {'ar': 'أسبوعي',   'en': 'Weekly',   'interval': '1wk',  'period': '5y',  'resample': None},
}

def tf_label(tf_key: str, lang: str) -> str:
    """Get the timeframe label in the correct language."""
    return TF_MAP.get(tf_key, {}).get(lang, tf_key)

# ─────────────────────────────────────────────────────────────
# 12. KEYBOARD BUILDERS (language-aware)
# ─────────────────────────────────────────────────────────────

def build_main_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_wolfe',    lang), callback_data="bot_wolfe")],
        [InlineKeyboardButton(t('btn_analyzer', lang), callback_data="bot_analyzer")],
        [InlineKeyboardButton(t('btn_qr',       lang), callback_data="bot_qr")],
        [InlineKeyboardButton(t('btn_language', lang), callback_data="bot_language")],
    ])

def build_tf_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(TF_MAP['30m'][lang], callback_data="scan_30m"),
            InlineKeyboardButton(TF_MAP['1h'][lang],  callback_data="scan_1h"),
        ],
        [
            InlineKeyboardButton(TF_MAP['2h'][lang],  callback_data="scan_2h"),
            InlineKeyboardButton(TF_MAP['4h'][lang],  callback_data="scan_4h"),
        ],
        [
            InlineKeyboardButton(TF_MAP['1d'][lang],  callback_data="scan_1d"),
            InlineKeyboardButton(TF_MAP['1w'][lang],  callback_data="scan_1w"),
        ],
        [InlineKeyboardButton(t('btn_back_main', lang), callback_data="back_to_main")],
    ])

def build_filter_keyboard(tf_key: str, lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(t('btn_bullish', lang), callback_data=f"filter_{tf_key}_bullish"),
            InlineKeyboardButton(t('btn_bearish', lang), callback_data=f"filter_{tf_key}_bearish"),
        ],
        [InlineKeyboardButton(t('btn_both', lang), callback_data=f"filter_{tf_key}_both")],
        [InlineKeyboardButton(t('btn_back', lang), callback_data="back_to_wolfe")],
    ])

def build_after_wolfe_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_new_scan',   lang), callback_data="bot_wolfe")],
        [InlineKeyboardButton(t('btn_main_menu',  lang), callback_data="back_to_main")],
    ])

def build_back_main_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_back_main', lang), callback_data="back_to_main")],
    ])

def build_qr_method_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_method_normal', lang), callback_data="qr_method_2")],
        [InlineKeyboardButton(t('btn_method_strict', lang), callback_data="qr_method_1")],
        [InlineKeyboardButton(t('btn_back_main',     lang), callback_data="back_to_main")],
    ])

def build_language_keyboard() -> InlineKeyboardMarkup:
    """Language selection keyboard — always shows both languages."""
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🇸🇦 العربية", callback_data="set_lang_ar"),
            InlineKeyboardButton("🇬🇧 English",  callback_data="set_lang_en"),
        ],
        [InlineKeyboardButton("🔙 Back / رجوع", callback_data="back_to_main")],
    ])

def build_qr_followup_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_qr_another', lang), callback_data="bot_qr")],
        [InlineKeyboardButton(t('btn_main_menu',  lang), callback_data="back_to_main")],
    ])

def build_analyzer_followup_keyboard(lang: str = 'ar') -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(t('btn_analyze_another', lang), callback_data="bot_analyzer")],
        [InlineKeyboardButton(t('btn_main_menu',       lang), callback_data="back_to_main")],
    ])

# ─────────────────────────────────────────────────────────────
# 15. HANDLERS (language-aware)
# ─────────────────────────────────────────────────────────────

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Preserve language across /start calls
    lang = get_lang(context)
    # Clear everything except language
    lang_saved = context.user_data.get('lang', 'ar')
    context.user_data.clear()
    context.user_data['lang'] = lang_saved
    lang = lang_saved

    await update.message.reply_text(
        t('main_menu_msg', lang),
        parse_mode="Markdown",
        reply_markup=build_main_keyboard(lang),
    )


async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    lang = get_lang(context)

    # ── Language selection ──
    if data == "bot_language":
        await query.edit_message_text(
            t('lang_menu', lang),
            parse_mode="Markdown",
            reply_markup=build_language_keyboard(),
        )
        return

    if data == "set_lang_ar":
        set_lang(context, 'ar')
        lang = 'ar'
        # Rebuild main menu in new language
        await query.edit_message_text(
            t('lang_changed_ar', lang) + "\n\n" + t('main_menu_msg', lang),
            parse_mode="Markdown",
            reply_markup=build_main_keyboard(lang),
        )
        return

    if data == "set_lang_en":
        set_lang(context, 'en')
        lang = 'en'
        await query.edit_message_text(
            t('lang_changed_en', lang) + "\n\n" + t('main_menu_msg', lang),
            parse_mode="Markdown",
            reply_markup=build_main_keyboard(lang),
        )
        return

    # ── Back to main ──
    if data == "back_to_main":
        lang_saved = context.user_data.get('lang', 'ar')
        context.user_data.clear()
        context.user_data['lang'] = lang_saved
        lang = lang_saved
        await query.edit_message_text(
            t('main_menu_msg', lang),
            parse_mode="Markdown",
            reply_markup=build_main_keyboard(lang),
        )
        return

    # ── Wolfe ──
    if data == "bot_wolfe":
        lang_saved = context.user_data.get('lang', 'ar')
        context.user_data.clear()
        context.user_data['lang'] = lang_saved
        lang = lang_saved
        await query.edit_message_text(
            t('wolfe_welcome', lang),
            parse_mode="Markdown",
            reply_markup=build_tf_keyboard(lang),
        )
        return

    # ── Analyzer ──
    if data == "bot_analyzer":
        lang_saved = context.user_data.get('lang', 'ar')
        context.user_data.clear()
        context.user_data['lang'] = lang_saved
        lang = lang_saved
        context.user_data['waiting_ticker'] = 'analyzer'
        await query.edit_message_text(
            t('analyzer_msg', lang),
            parse_mode="Markdown",
            reply_markup=build_back_main_keyboard(lang),
        )
        return

    # ── QR ──
    if data == "bot_qr":
        lang_saved = context.user_data.get('lang', 'ar')
        context.user_data.clear()
        context.user_data['lang'] = lang_saved
        lang = lang_saved
        await query.edit_message_text(
            t('qr_welcome', lang),
            parse_mode="Markdown",
            reply_markup=build_qr_method_keyboard(lang),
        )
        return

    if data in ("qr_method_1", "qr_method_2"):
        method = 1 if data == "qr_method_1" else 2
        context.user_data['waiting_ticker'] = 'qr'
        context.user_data['qr_method'] = method
        await query.edit_message_text(
            t('qr_ticker_msg', lang),
            parse_mode="Markdown",
            reply_markup=build_back_main_keyboard(lang),
        )
        return

    if data == "back_to_wolfe":
        await query.edit_message_text(
            t('wolfe_welcome', lang),
            parse_mode="Markdown",
            reply_markup=build_tf_keyboard(lang),
        )
        return

    # ── Timeframe selection ──
    if data.startswith("scan_"):
        tf_key = data[5:]
        if tf_key not in TF_MAP:
            await query.edit_message_text(
                t('unknown_tf', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
            return
        lbl = tf_label(tf_key, lang)
        await query.edit_message_text(
            f"⏱ {'الفاصل' if lang == 'ar' else 'Timeframe'}: *{lbl}*\n\n"
            f"{'اختر الفلتر' if lang == 'ar' else 'Choose filter'}:",
            parse_mode="Markdown",
            reply_markup=build_filter_keyboard(tf_key, lang),
        )
        return

    # ── Filter selection → scan ──
    if data.startswith("filter_"):
        parts = data.split("_", 2)
        if len(parts) != 3:
            await query.edit_message_text(
                t('invalid_data', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
            return
        _, tf_key, direction = parts
        if tf_key not in TF_MAP:
            await query.edit_message_text(
                t('unknown_tf', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
            return

        tf_cfg      = TF_MAP[tf_key]
        lbl         = tf_label(tf_key, lang)
        interval    = tf_cfg['interval']
        period      = tf_cfg['period']
        resample_rule = tf_cfg['resample']
        chat_id     = query.message.chat_id

        await query.edit_message_text(
            t('scanning', lang, count=len(TADAWUL_TICKERS), tf=lbl),
            parse_mode="Markdown",
        )

        loop = asyncio.get_event_loop()
        results, ohlc_data = await loop.run_in_executor(
            _executor, scan_tickers,
            TADAWUL_TICKERS, period, interval, resample_rule,
        )

        bullish_list = []
        bearish_list = []
        is_intraday  = interval not in ('1d', '1wk')

        for tk, patterns in results.items():
            for r in patterns:
                pct  = ((r['target_price'] - r['entry_price']) / r['entry_price']) * 100
                item = {
                    'ticker':     tk,
                    'name':       get_name(tk),
                    'last_close': r['last_close'],
                    'entry':      round(r['entry_price'], 2),
                    'target':     r['target_price'],
                    'pct':        round(pct, 1),
                    'p5_date': (
                        r['points'][5]['date'].strftime('%Y-%m-%d %H:%M')
                        if is_intraday
                        else r['points'][5]['date'].strftime('%Y-%m-%d')
                    ),
                    '_r':  r,
                    '_df': ohlc_data[tk],
                }
                if r['direction'] == 'Bullish':
                    bullish_list.append(item)
                else:
                    bearish_list.append(item)

        bullish_list.sort(key=lambda x: x['pct'], reverse=True)
        bearish_list.sort(key=lambda x: x['pct'])

        show_bull = direction in ('bullish', 'both')
        show_bear = direction in ('bearish', 'both')

        summary = t('scan_complete', lang, tf=lbl)
        if show_bull:
            summary += t('bullish_count', lang, n=len(bullish_list))
        if show_bear:
            summary += t('bearish_count', lang, n=len(bearish_list))
        if not bullish_list and not bearish_list:
            summary += t('no_results', lang)

        await context.bot.send_message(
            chat_id=chat_id, text=summary, parse_mode="Markdown"
        )

        if show_bull and bullish_list:
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('bullish_header', lang),
                parse_mode="Markdown",
            )
            for item in bullish_list:
                try:
                    buf = plot_wolfe_chart(item['ticker'], item['_df'], item['_r'], lbl, lang)  # ← add lang
                    await context.bot.send_photo(chat_id=chat_id, photo=buf)
                except Exception as e:
                    logger.error(f"Chart error {item['ticker']}: {e}")
                msg = t('wolfe_card_bullish', lang,
                        code=item['ticker'].split('.')[0],
                        name=item['name'], tf=lbl,
                        close=item['last_close'], entry=item['entry'],
                        target=item['target'], pct=item['pct'],
                        date=item['p5_date'])
                await context.bot.send_message(
                    chat_id=chat_id, text=msg, parse_mode="Markdown"
                )

        if show_bear and bearish_list:
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('bearish_header', lang),
                parse_mode="Markdown",
            )
            for item in bearish_list:
                try:
                    buf = plot_wolfe_chart(item['ticker'], item['_df'], item['_r'], lbl, lang)  # ← add lang
                    await context.bot.send_photo(chat_id=chat_id, photo=buf)
                except Exception as e:
                    logger.error(f"Chart error {item['ticker']}: {e}")
                msg = t('wolfe_card_bearish', lang,
                        code=item['ticker'].split('.')[0],
                        name=item['name'], tf=lbl,
                        close=item['last_close'], entry=item['entry'],
                        target=item['target'], pct=item['pct'],
                        date=item['p5_date'])
                await context.bot.send_message(
                    chat_id=chat_id, text=msg, parse_mode="Markdown"
                )

        await context.bot.send_message(
            chat_id=chat_id,
            text=t('scan_done', lang),
            parse_mode="Markdown",
            reply_markup=build_after_wolfe_keyboard(lang),
        )
        return


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode = context.user_data.get('waiting_ticker')
    if not mode:
        return

    lang         = get_lang(context)
    ticker_input = update.message.text.strip()
    chat_id      = update.effective_chat.id

    # ── QR analysis ──
    if mode == 'qr':
        method   = context.user_data.get('qr_method', 1)
        proc_msg = await update.message.reply_text(
            t('processing_qr', lang, ticker=ticker_input),
            parse_mode="Markdown",
        )
        try:
            loop = asyncio.get_event_loop()
            # In text_handler, QR section:
            combined_buf, summary, display_sym = await loop.run_in_executor(
                _executor, _qr_analyze_sync, ticker_input, method, lang   # ← add lang
            )

            # Preserve lang after clear
            lang_saved = context.user_data.get('lang', 'ar')
            context.user_data.clear()
            context.user_data['lang'] = lang_saved

            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=t('analysis_complete', lang, ticker=display_sym),
                parse_mode="Markdown",
            )
            await context.bot.send_photo(
                chat_id=chat_id,
                photo=combined_buf,
                caption=summary,
                parse_mode="Markdown",
            )
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('qr_followup', lang),
                reply_markup=build_qr_followup_keyboard(lang),
            )
        except ValueError as e:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=str(e),
            )
            context.user_data['waiting_ticker'] = 'qr'
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('retry_qr', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
        except Exception as e:
            logger.error(f"QR error: {e}", exc_info=True)
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=t('error_generic', lang, err=str(e)[:200]),
                parse_mode="Markdown",
            )
            context.user_data['waiting_ticker'] = 'qr'
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('retry_again', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
        return

    # ── PDF Analyzer ──
    if mode == 'analyzer':
        proc_msg = await update.message.reply_text(
            t('processing_pdf', lang, ticker=ticker_input),
            parse_mode="Markdown",
        )
        try:
            loop = asyncio.get_event_loop()
            pdf_buf, summary, display_ticker = await loop.run_in_executor(
                _executor, _build_report_sync, ticker_input, lang   # ← add lang
            )
            lang_saved = context.user_data.get('lang', 'ar')
            context.user_data.clear()
            context.user_data['lang'] = lang_saved

            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=t('analysis_complete', lang, ticker=display_ticker),
                parse_mode="Markdown",
            )
            await context.bot.send_document(
                chat_id=chat_id,
                document=pdf_buf,
                filename=f"{ticker_input.replace('.', '_')}_Report.pdf",
                caption=summary,
                parse_mode="Markdown",
            )
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('pdf_followup', lang),
                reply_markup=build_analyzer_followup_keyboard(lang),
            )
        except ValueError as e:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=str(e),
            )
            context.user_data['waiting_ticker'] = 'analyzer'
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('retry_analyzer', lang),
                reply_markup=build_back_main_keyboard(lang),
            )
        except Exception as e:
            logger.error(f"Report error: {e}", exc_info=True)
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=proc_msg.message_id,
                text=t('error_analysis', lang, err=str(e)[:200]),
                parse_mode="Markdown",
            )
            context.user_data['waiting_ticker'] = 'analyzer'
            await context.bot.send_message(
                chat_id=chat_id,
                text=t('retry_again', lang),
                reply_markup=build_back_main_keyboard(lang),
            )

# ─────────────────────────────────────────────────────────────
# 16. THREAD POOL & MAIN
# ─────────────────────────────────────────────────────────────
_executor = ThreadPoolExecutor(max_workers=4)

def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CallbackQueryHandler(button_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler))

    RENDER_EXTERNAL_URL = os.environ.get("RENDER_EXTERNAL_URL")
    PORT = int(os.environ.get("PORT", 10000))

    if RENDER_EXTERNAL_URL:
        webhook_url = f"{RENDER_EXTERNAL_URL}/webhook"

        async def home(_request):
            return aio_web.Response(text=LANDING_HTML, content_type='text/html')

        async def webhook_route(request):
            data   = await request.json()
            update = Update.de_json(data, app.bot)
            await app.update_queue.put(update)
            return aio_web.Response(text='OK')

        async def run_all():
            await app.bot.set_webhook(webhook_url)
            logger.info(f"Webhook set → {webhook_url}")
            web_app = aio_web.Application()
            web_app.router.add_get('/', home)
            web_app.router.add_post('/webhook', webhook_route)
            runner = aio_web.AppRunner(web_app)
            await runner.setup()
            await aio_web.TCPSite(runner, '0.0.0.0', PORT).start()
            logger.info(f"Server listening on port {PORT}")
            async with app:
                await app.start()
                await asyncio.Event().wait()
                await app.stop()

        asyncio.run(run_all())
    else:
        logger.info("Starting polling (local dev)")
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()

