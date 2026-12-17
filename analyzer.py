import io
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytesseract
from PIL import Image
from pypdf import PdfReader

try:
    import fitz
except Exception:
    fitz = None

try:
    import spacy
except Exception:
    spacy = None

ROOT = Path(__file__).parent
_RAPID_OCR = None
OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
DEFAULT_LLM_MODELS = ('cyberscan-qwen3b', 'qwen2.5:3b', 'qwen2.5:1.5b')


def _get_rapid_ocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def redact(text: str) -> str:
    """Best-effort redaction of secret credentials without stripping triage IDs."""
    text = re.sub(
        r'(?i)\b(otp|pin|password|passcode|cvv|seed\s*phrase|private\s*key)(\s*(?:is|was|:|=)\s*|\s+)(\S+)',
        lambda m: (
            m[1] + m[2] + '[REDACTED]'
            if (
                m[1].lower() in ('password', 'passcode', 'seed phrase', 'private key')
                and m[2].strip() in (':', '=', 'is', 'was')
            )
            or any(c.isdigit() for c in m[3])
            else m[0]
        ),
        text,
    )
    return re.sub(
        r'(ఓటీపీ|పిన్|పాస్‌వర్డ్|ओटीपी|पिन|पासवर्ड)(\s*(?:is|was|:|=|-)?\s+)(\S+)',
        lambda m: m[1] + m[2] + '[REDACTED]' if any(c.isdigit() for c in m[3]) or m[2].strip() in (':', '=', '-') else m[0],
        text,
    )


def _configure_tessdata():
    local_tessdata = ROOT / 'tessdata'
    if local_tessdata.is_dir():
        os.environ['TESSDATA_PREFIX'] = str(local_tessdata)


def _find_tesseract() -> str | None:
    return shutil.which('tesseract') or next(
        (
            str(p)
            for p in [
                Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Tesseract-OCR/tesseract.exe',
                Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs/Tesseract-OCR/tesseract.exe',
            ]
            if p.is_file()
        ),
        None,
    )


def _preprocess_for_tesseract(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert('RGB'))
    h, w = rgb.shape[:2]
    if min(w, h) < 1100:
        scale = 2 if max(w, h) < 2200 else 1.5
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(np.mean(gray)) < 120.0:
        gray = cv2.bitwise_not(gray)
    # Mild contrast normalization without aggressive blurring of crisp UI screenshots
    if float(np.std(gray)) < 45.0:
        gray = cv2.createCLAHE(clipLimit=2.0).apply(gray)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return gray


def ocr(image: Image.Image, lang: str = 'eng+tel+hin') -> str:
    exe = _find_tesseract()
    if exe:
        _configure_tessdata()
        pytesseract.pytesseract.tesseract_cmd = exe
        processed = _preprocess_for_tesseract(image)
        return pytesseract.image_to_string(processed, lang=lang, config='--oem 3 --psm 3', timeout=60)
    try:
        arr = np.array(image.convert('RGB'))
        eng = _get_rapid_ocr()
        best = eng(arr, text_score=0.1)[0] or []
        if not best or min(float(x[2]) for x in best) < 0.7:
            alt = eng(arr, unclip_ratio=2.0, box_thresh=0.2, text_score=0.2)[0] or []
            if sum(float(x[2]) for x in alt if float(x[2]) >= 0.5) > sum(
                float(x[2]) for x in best if float(x[2]) >= 0.5
            ):
                best = alt
        return '\n'.join(item[1] for item in best if float(item[2]) >= 0.4)
    except Exception as exc:
        raise RuntimeError('Install Tesseract OCR and add its installation folder to PATH.') from exc


def read_document(data: bytes, name: str, progress=lambda x: None, lang: str = 'eng+tel+hin') -> str:
    if len(data) > 25 * 1024 * 1024:
        raise ValueError('Maximum upload size is 25 MB.')
    if name.lower().endswith('.pdf'):
        if fitz is not None:
            with fitz.open(stream=data, filetype='pdf') as doc:
                if doc.needs_pass:
                    raise ValueError('Password protected PDF is unsupported.')
                if len(doc) > 30:
                    raise ValueError('Maximum 30 pages.')
                parts = []
                for i, p in enumerate(doc):
                    text = p.get_text().strip()
                    if len(text) < 40:
                        pix = p.get_pixmap(dpi=200, alpha=False)
                        text = ocr(Image.frombytes('RGB', (pix.width, pix.height), pix.samples), lang=lang)
                    parts.append(text)
                    progress((i + 1) / len(doc))
                return redact('\n\n'.join(parts))

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError('Password protected PDF is unsupported.')
        if len(reader.pages) > 30:
            raise ValueError('Maximum 30 pages.')
        parts = []
        for i, p in enumerate(reader.pages):
            text = (p.extract_text() or '').strip()
            if len(text) < 40 and p.images:
                ocr_parts = []
                for img in p.images:
                    with Image.open(io.BytesIO(img.data)) as im:
                        ocr_parts.append(ocr(im, lang=lang).strip())
                text = '\n'.join(t for t in ocr_parts if t)
            parts.append(text)
            progress((i + 1) / len(reader.pages))
        return redact('\n\n'.join(parts))

    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 30_000_000:
            raise ValueError('Image exceeds 30 megapixels.')
        text = ocr(im, lang=lang)
        progress(1.0)
        return redact(text)


PATTERNS = {
    'Complaint ID': r'(?im)^(?:complaint|case|fir|ticket|ref(?:erence)?)\s*(?:id|no\.?|number)\s*[:#]\s*([^\n]+)',
    'Victim name': r'(?im)^(?:victim(?:\s+name)?|complainant(?:\s+name)?|applicant(?:\s+name)?|reported\s+by|name)\s*:\s*([^\n]+)',
    'Incident date': (
        r'(?im)(?:(?:incident\s+date|date\s+of\s+incident|occurred\s+on|date)\s*:\s*([^\n]+)'
        r'|\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b)'
    ),
    'Location': r'(?im)^(?:location|city|address|state|place)\s*:\s*([^\n]+)',
    'Phone numbers': r'(?<![\dA-Za-z])(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?![\dA-Za-z])|(?<![\dA-Za-z])\+\d{1,3}[\s-]?\d{6,12}(?![\dA-Za-z])',
    'Email addresses': r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b',
    'Suspicious URLs': r'(?:https?://[^\s<>]+|www\.[^\s<>]+|\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|cutt\.ly)/[^\s<>]+)',
    'IP addresses': r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
    'Financial loss': (
        r'(?i)(?:(?:₹|INR|Rs\.?|USD|\$|€|EUR|£|GBP)\s*\d[\d,]*(?:\.\d{1,2})?(?:\s*(?:lakhs?|lacs?|crores?|millions?|k))?(?:\s*/-)?'
        r'|\b\d[\d,]*(?:\.\d{1,2})?\s*(?:lakhs?|lacs?|crores?|millions?|k)?\s*(?:rupees|INR|USD|dollars|EUR|euros|GBP|pounds)\b'
        r'|\b\d[\d,]*(?:\.\d{1,2})?/-)'
    ),
    'Bank names': (
        r'(?i)(?<![.-])\b(?:State Bank of India|SBI|HDFC Bank|HDFC|ICICI Bank|ICICI|Axis Bank|Punjab National Bank|PNB|'
        r'Kotak Mahindra Bank|Kotak|Bank of Baroda|Canara Bank|Union Bank|IndusInd Bank|Yes Bank|'
        r'IDFC First Bank|Federal Bank|Paytm Payments Bank|Airtel Payments Bank|HSBC|Citibank|Chase|Bank of America)\b(?![.-])'
    ),
    'Bank account numbers': r'(?i)(?:account\s*(?:number|no\.?|#)|a/c\s*(?:no\.?)?)\s*[:#]?\s*([X*\d]{6,18})',
    'UPI IDs': (
        r'(?i)\b[\w.-]+@(?:upi|ybl|ibl|axl|paytm|okaxis|oksbi|okhdfcbank|okicici|apl|yapl|rapl|'
        r'waicici|waaxis|okbizaxis|fbl|pingpay|jupiteraxis|barodampay|pnb|cnrb|unionbank|kotak|'
        r'indus|yesbank|sbi|icici|hdfcbank|federal|axisbank)\b'
    ),
    'Transaction IDs and UTR numbers': r'(?i)(?:transaction\s*(?:id|no\.?|number)|txn\s*(?:id|no\.?)|utr(?:\s*(?:no\.?|number))?|rrn)\s*[:#]?\s*([A-Z0-9]{6,30})',
    'Communication channels': (
        r'(?i)\b(?:WhatsApp|SMS|text message|email|Telegram|Instagram|Facebook|LinkedIn|Twitter|Discord|Signal|'
        r'phone call|voice call|caller|website|portal|APK)\b'
    ),
}

INDICATORS = (
    r'(?i)(?:\b(?:'
    r'counterfeit login page|fake (?:login|portal|website|page|link|app|buyer|seller|recruiter|brokerage|trading|tracking)|'
    r'collect request|qr code|guaranteed returns|registration fee|training deposit|interview fee|security deposit|caution money|'
    r'never delivered|never arrived|never shipped|blocked contact|empty box|without permission|without consent|'
    r'private video|intimate (?:images?|photos?|photographs?|screenshots?|material|clips?)|explicit (?:images?|material|videos?|clips?)|'
    r'remote access|digital arrest|ransom (?:note|demand|message)|credit card|two-factor|locked out|bank support|'
    r'google pay|phonepe|fake|fraudulent|spoofed|counterfeit|bogus|cloned|lookalike|scam\w*|deceptive|impersonat\w*|impostor|'
    r'phish\w*|smishing|vishing|otp|kyc|pin|cvv|credentials|password|login|sign-?in|portal|link|url|'
    r'ransom\w*|encrypted|decryption|decryptor|locked|bitcoin|monero|cryptocurrency|extort\w*|'
    r'malware|spyware|trojan|keylogger|infostealer|adware|backdoor|apk|executable|unauthorized|virus|hijack\w*|hack\w*|compromis\w*|'
    r'identity|aadhaar|pan|passport|ssn|documents|loan|recovery|2fa|session\w*|'
    r'upi|debited|deducted|autopay|mandate|refund|paytm|bhim|'
    r'withdrawals?|trading|investment|forex|broker\w*|ponzi|deposit|margin|'
    r'recruiter|job offer|task scam|seller|merchant|tracking|'
    r'blackmail\w*|nude|morph\w*|webcam|sextortion|'
    r'police|customs|warrant|cbi|anydesk|teamviewer|screen shar\w*|threatened'
    r')\b|'
    r'నకిలీ|మోసం|మోసపూరిత|ఓటీపీ|లింక్|కేవైసీ|లాగిన్|పాస్‌వర్డ్|రాన్సమ్|ఎన్‌క్రిప్ట్|బిట్‌కాయిన్|క్రిప్టో|'
    r'స్పైవేర్|ట్రోజన్|మాల్వేర్|వైరస్|ఏపీకే|కీలాగర్|హ్యాక్|హైజాక్|యూపీఐ|క్యూఆర్|కలెక్ట్|పిన్|డెబిట్|'
    r'డిజిటల్ అరెస్ట్|ఎనీడెస్క్|రిమోట్ యాక్సెస్|ఆధార్|ప్యాన్|రుణం|లోన్|పెట్టుబడి|ట్రేడింగ్|ఉద్యోగం|రిక్రూటర్|డెలివరీ|బ్లాక్‌మెయిల్|అసభ్యకర|'
    r'नकली|फर्जी|धोखाधड़ी|ठग|ओटीपी|लिंक|केवाईसी|लॉगिन|पासवर्ड|फिरौती|रैंसम|एन्क्रिप्ट|बिटकॉइन|क्रिप्टो|'
    r'स्पाइवेयर|ट्रोजन|मालवेयर|वायरस|एपीके|कीलॉगर|हैक|हाईजैक|यूपीआई|क्यूआर|कलेक्ट|पिन|डेबिट|'
    r'डिजिटल अरेस्ट|एनीडेस्क|रिमोट एक्सेस|आधार|पैन|लोन|कर्ज|निवेश|ट्रेडिंग|नौकरी|रिक्रूटर|डिलीवरी|ब्लैकमेल|अश्लील)'
)

CATEGORY_INDICATORS = {
    'Phishing': r'(?i)(?:\b(?:email|inbox|webmail|login|sign-?in|portal|credentials|spoofed|cloned|lookalike|link|phish\w*)\b|ఈమెయిల్|లాగిన్|పోర్టల్|లింక్|ईमेल|लॉगिन|पोर्टल|लिंक)',
    'Smishing': r'(?i)(?:\b(?:sms|text message|bit\.ly|kyc|sim|link|parcel|toll|electricity|challan)\b|ఎస్ఎంఎస్|కేవైసీ|లింక్|एसएमएस|केवाईसी|लिंक)',
    'Vishing': r'(?i)(?:\b(?:caller|phone call|voice call|phoned|telephon\w*|digital arrest|anydesk|remote access|otp|pin|cvv)\b|ఫోన్ కాల్|ఓటీపీ|డిజిటల్ అరెస్ట్|ఎనీడెస్క్|फोन कॉल|ओटीपी|डिजिटल अरेस्ट|एनीडेस्क)',
    'Ransomware': r'(?i)(?:\b(?:ransom\w*|encrypted|decrypt\w*|locked|bitcoin|monero|cryptocurrency|extension|readme)\b|రాన్సమ్|ఎన్‌క్రిప్ట్|బిట్‌కాయిన్|फिरौती|रैंसम|एन्क्रिप्ट|बिटकॉइन)',
    'Malware Infection': r'(?i)(?:\b(?:malware|spyware|trojan|keylogger|infostealer|apk|executable|backdoor|antivirus|virus|sideload\w*)\b|మాల్వేర్|స్పైవేర్|ట్రోజన్|ఏపీకే|వైరస్|मालवेयर|स्पाइवेयर|ट्रोजन|एपीके|वायरस)',
    'Identity Theft': r'(?i)(?:\b(?:identity|aadhaar|pan|passport|ssn|documents|loan|credit card|sim|forged|without permission|without consent)\b|ఆధార్|ప్యాన్|లోన్|రుణం|గుర్తింపు|आधार|पैन|लोन|कर्ज|पहचान)',
    'Account Takeover': r'(?i)(?:\b(?:hijack\w*|hack\w*|takeover|locked out|recovery|2fa|two-factor|session\w*|password.*changed|changed.*password)\b|హ్యాక్|హైజాక్|లాక్|हैक|हाईजैक|रिकवरी)',
    'UPI Fraud': r'(?i)(?:\b(?:upi|qr code|collect request|phonepe|google pay|paytm|bhim|autopay|mandate|debited|deducted)\b|యూపీఐ|క్యూఆర్|కలెక్ట్|డెబిట్|यूपीआई|क्यूआर|कलेक्ट|डेबिट)',
    'Investment Fraud': r'(?i)(?:\b(?:investment|trading|forex|crypto\w*|broker\w*|guaranteed returns|withdrawals?|ponzi|ipo|margin)\b|పెట్టుబడి|ట్రేడింగ్|విత్‌డ్రా|నिवेश|निवेश|ट्रेडिंग|विड्रॉल)',
    'Job Fraud': r'(?i)(?:\b(?:job|recruiter|employer|offer letter|registration fee|training deposit|interview fee|onboarding|task)\b|ఉద్యోగం|రిక్రూటర్|ఫీజు|नौकरी|रिक्रूटर|फीस)',
    'Online Shopping Fraud': r'(?i)(?:\b(?:seller|merchant|online store|shopping|e-commerce|tracking|never delivered|never arrived|never shipped|olx|parcel)\b|డెలివరీ|సెల్లర్|వస్తువు|डिलीवरी|विक्रेता|सामान)',
    'Sextortion': r'(?i)(?:\b(?:intimate|explicit|nude|morph\w*|private video|sexual|blackmail\w*|extort\w*|webcam|sextortion)\b|బ్లాక్‌మెయిల్|ప్రైవేట్ వీడియో|అసభ్యకర|ब्लैकमेल|निजी वीडियो|अश्लील)',
}

CATEGORY_ACTIONS = {
    'Phishing': [
        'Do not click links or submit credentials; reset affected passwords from the official website/app.',
        'Enable multi-factor authentication (MFA) and inspect email/bank login history for unauthorized sessions.',
    ],
    'Smishing': [
        'Do not open SMS links or install attached APKs; block the sender and report the number to your carrier/1930.',
        'Verify any KYC, utility, or courier alerts solely through official apps or customer care numbers.',
    ],
    'Vishing': [
        'Hang up immediately, uninstall any remote-access tools (e.g. AnyDesk/TeamViewer), and never share OTPs or PINs.',
        'Note the caller number and call your bank’s official helpline directly if money or card details were shared.',
    ],
    'Ransomware': [
        'Disconnect affected systems from Wi-Fi, LAN, and shared drives immediately; do not pay the ransom.',
        'Preserve ransom notes and encrypted samples for qualified incident response; restore from clean offline backups.',
    ],
    'Malware Infection': [
        'Disconnect the device from the internet, uninstall suspicious APKs/software, and run a full security scan.',
        'Change all banking, email, and wallet passwords from a separate trusted device and revoke active sessions.',
    ],
    'Identity Theft': [
        'Place a fraud alert or credit freeze with credit bureaus and dispute unauthorized loans or SIM registrations.',
        'Notify your bank and telecom provider with copies of your identity documents and file a formal cybercrime report.',
    ],
    'Account Takeover': [
        'Use official account recovery immediately, terminate all unknown active sessions, and reset passwords + 2FA.',
        'Check recovery email, phone numbers, and inbox forwarding rules for unauthorized attacker changes.',
    ],
    'UPI Fraud': [
        'Call your bank and India cybercrime helpline 1930 (or report at cybercrime.gov.in) immediately with UTR/transaction IDs to request a lien/freeze.',
        'Revoke unknown UPI autopay mandates and never enter a UPI PIN or scan a QR code to receive money.',
    ],
    'Investment Fraud': [
        'Stop sending any further deposits, withdrawal taxes, or clearance fees—do not trust fabricated app balances.',
        'Preserve chat logs, bank/UPI transfer receipts, and platform URLs for bank dispute and law enforcement reporting.',
    ],
    'Job Fraud': [
        'Stop paying registration, training, interview, or task deposits; legitimate employers do not charge onboarding fees.',
        'Save offer letters, recruiter chats, and payment UTRs for reporting to cybercrime portals and job platforms.',
    ],
    'Online Shopping Fraud': [
        'Contact your bank/payment provider promptly to raise a chargeback or dispute with the merchant details and receipts.',
        'Preserve order confirmations, fake tracking numbers, seller profiles, and payment screenshots.',
    ],
    'Sextortion': [
        'Stop all contact immediately and do not pay—paying rarely stops blackmailers and often leads to more demands.',
        'Preserve threatening messages, account handles, and payment requests securely, and seek trusted support or police assistance.',
    ],
}

_HEADER_PREFIX_RE = re.compile(
    r'^(?:fictional complaint|complaint\s*(?:id|no\.?|number)|victim(?:\s+name)?|complainant(?:\s+name)?|'
    r'applicant(?:\s+name)?|incident\s+date|date\s+of\s+incident|date|location|city|address|state|place)\s*(?::|$)',
    re.I,
)
_SECTION_STOP_RE = re.compile(
    r'^(?:evidence|attachments|financial loss|amount|phone(?:\s+numbers?)?|email(?:\s+addresses?)?|'
    r'bank(?:\s+names?)?|account(?:\s+number)?|upi(?:\s+id)?|transaction(?:\s+id)?|utr|'
    r'submitted\s+by|reported\s+by|signature|reference)\s*:',
    re.I,
)


_CURRENCY_MAP = {
    '₹': '₹', 'rs': '₹', 'inr': '₹', 'rupees': '₹', '/-': '₹', 'రూ': '₹', 'రూపాయలు': '₹', 'रुपये': '₹', 'रुपए': '₹',
    '$': '$', 'usd': '$', 'dollars': '$',
    '€': '€', 'eur': '€', 'euros': '€',
    '£': '£', 'gbp': '£', 'pounds': '£',
}
_SCALE_MAP = {
    'k': 1_000,
    'lakh': 100_000, 'lakhs': 100_000, 'lac': 100_000, 'lacs': 100_000, 'లక్ష': 100_000, 'లక్షలు': 100_000, 'लाख': 100_000,
    'crore': 10_000_000, 'crores': 10_000_000, 'కోటి': 10_000_000, 'కోట్లు': 10_000_000, 'करोड़': 10_000_000,
    'million': 1_000_000, 'millions': 1_000_000,
}
_AMOUNT_RE = re.compile(
    r'(?i)(?:'
    r'(?P<pre_cur>₹|INR|Rs\.?|రూ\.?|USD|\$|€|EUR|£|GBP)\s*(?P<pre_num>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<pre_scale>lakhs?|lacs?|crores?|millions?|లక్షలు|లక్ష|కోట్లు|కోటి|लाख|करोड़|k)?(?:\s*/-)?'
    r'|(?P<post_num>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<post_scale>lakhs?|lacs?|crores?|millions?|లక్షలు|లక్ష|కోట్లు|కోటి|लाख|करोड़|k)?\s*(?P<post_cur>rupees|INR|USD|dollars|EUR|euros|GBP|pounds|రూపాయలు|रुपये|रुपए|/-)'
    r'|\b(?:loss|lost|debited|deducted|paid|transferred|sent|deposited|charged|extorted|scammed|defrauded)\s+(?:of\s+|for\s+|worth\s+|around\s+)?(?P<bare_num>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<bare_scale>lakhs?|lacs?|crores?|millions?|k)?\b'
    r')'
)
_TOTAL_CTX_RE = re.compile(
    r'(?im)(?:(?:total\s+(?:financial\s+)?loss|financial\s+loss|total\s+amount\s+lost|amount\s+lost|total\s+lost|total\s+debited|total\s+paid|total\s+transferred|total\s+scammed|in\s+total|altogether)\s*(?:of|is|was|:|=|-)?\s*$|'
    r'^\s*(?:total\s+(?:financial\s+)?loss|financial\s+loss|total\s+amount\s+lost|amount\s+lost|total\s+debited|total\s+paid)\b)'
)
_LOSS_VERB_RE = re.compile(
    r'(?i)\b(?:loss|lost|debited|deducted|paid|transferred|sent|deposited|charged|extorted|scammed|defrauded|withdrawn|fee|deposit|payment|amount)\b'
)
_NON_LOSS_CTX_RE = re.compile(
    r'(?i)\b(?:promised|guaranteed|expected|projected|imaginary|fabricated|virtual|displayed|showing|shown|salary|package|stipend|reward|cashback|credit\s+limit|mrp)\b'
)


def _fmt_amount(symbol: str, value: float) -> str:
    rounded = round(value, 2)
    if rounded.is_integer():
        return f'{symbol}{int(rounded):,}'
    return f'{symbol}{rounded:,.2f}'


def calculate_financial_loss(text: str) -> tuple[list[str], str]:
    """Parse amounts, exclude non-loss promises, avoid double-counting totals, and sum losses per currency."""
    explicit_totals: dict[str, list[float]] = {}
    line_items: dict[str, list[float]] = {}

    for m in _AMOUNT_RE.finditer(text):
        raw_cur = (m.group('pre_cur') or m.group('post_cur') or '').lower().rstrip('.')
        symbol = _CURRENCY_MAP.get(raw_cur, '₹' if re.search(r'(?i)\b(?:upi|utr|inr|rs|rupees|lakh|crore|sbi|hdfc|icici|paytm|phonepe)\b', text) else '')
        num_str = m.group('pre_num') or m.group('post_num') or m.group('bare_num')
        scale_str = (m.group('pre_scale') or m.group('post_scale') or m.group('bare_scale') or '').lower()
        val = float(num_str.replace(',', '')) * _SCALE_MAP.get(scale_str, 1)
        if val <= 0:
            continue

        before = text[max(0, m.start() - 60) : m.start()]
        after = text[m.end() : min(len(text), m.end() + 40)]
        local_ctx = before[-35:] + ' ' + after[:25]

        # Skip non-loss figures (e.g. "promised Rs. 50,000 returns") unless a loss verb directly governs this span
        if _NON_LOSS_CTX_RE.search(before[-40:]) and not _LOSS_VERB_RE.search(before[-20:]):
            continue

        is_total = bool(_TOTAL_CTX_RE.search(before) or re.search(r'(?i)\b(?:in\s+total|altogether)\b', after[:20]))
        if is_total:
            explicit_totals.setdefault(symbol, []).append(val)
        else:
            line_items.setdefault(symbol, []).append(val)

    formatted = []
    headline_parts = []
    for symbol in dict.fromkeys(list(explicit_totals.keys()) + list(line_items.keys())):
        totals = explicit_totals.get(symbol, [])
        items = line_items.get(symbol, [])
        if totals:
            total_val = totals[-1]
            if len(items) >= 2 and abs(sum(items) - total_val) < 0.01:
                breakdown = ' + '.join(_fmt_amount(symbol, x) for x in items)
                formatted.append(f'{_fmt_amount(symbol, total_val)} ({breakdown})')
            else:
                formatted.append(_fmt_amount(symbol, total_val))
            headline_parts.append(_fmt_amount(symbol, total_val))
        elif items:
            total_val = sum(items)
            if len(items) >= 2:
                breakdown = ' + '.join(_fmt_amount(symbol, x) for x in items)
                formatted.append(f'{_fmt_amount(symbol, total_val)} ({breakdown})')
            else:
                formatted.append(_fmt_amount(symbol, total_val))
            headline_parts.append(_fmt_amount(symbol, total_val))

    return formatted, (' + '.join(headline_parts) if headline_parts else 'Not reported')


def extract_description(text: str) -> str:
    """Extract the core complaint narrative cleanly, stripping wrapper headers/trailing fields."""
    m = re.search(
        r'(?im)^\s*(?:complaint\s+description|description|incident\s+details|incident\s+summary|details|వివరణ|ఫిర్యాదు\s+వివరాలు|विवरण|शिकायत\s+विवरण)\s*:\s*',
        text,
    )
    if m:
        tail = text[m.end() :]
        lines = []
        for line in tail.splitlines():
            if lines and _SECTION_STOP_RE.match(line.strip()):
                break
            lines.append(line)
        desc = '\n'.join(lines).strip()
        if desc:
            return desc

    body_lines = [line.strip() for line in text.splitlines() if line.strip() and not _HEADER_PREFIX_RE.match(line.strip())]
    return '\n'.join(body_lines).strip() or text.strip()


def _resolve_ollama_model(preferred: str | None = None) -> str | None:
    try:
        req = urllib.request.Request(f'{OLLAMA_URL}/api/tags', method='GET')
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        installed = [m.get('name', '') for m in data.get('models', [])]
        if not installed:
            return None
        candidates = ([preferred] if preferred else []) + list(DEFAULT_LLM_MODELS)
        for cand in candidates:
            if not cand:
                continue
            if cand in installed:
                return cand
            for inst in installed:
                if inst.split(':')[0] == cand.split(':')[0] and ':' not in cand:
                    return inst
        return None
    except Exception:
        return None


ALLOWED_CATEGORIES = set(CATEGORY_ACTIONS.keys())
_CATEGORY_LOOKUP = {k.lower(): k for k in ALLOWED_CATEGORIES}


def _normalize_category(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    sl = s.lower()
    if sl in ('unknown', 'unknown / insufficient information', 'insufficient information', 'none', 'not cybercrime'):
        return 'Unknown / Insufficient Information' if 'unknown' in sl or 'insufficient' in sl or 'not' in sl else None
    if sl in _CATEGORY_LOOKUP:
        return _CATEGORY_LOOKUP[sl]
    for k_low, k_canon in _CATEGORY_LOOKUP.items():
        if k_low in sl or sl in k_low:
            return k_canon
    return None


def _ollama_semantic_triage(
    text: str,
    top_three: list[dict],
    model_name: str | None = None,
) -> tuple[dict | None, str | None]:
    chosen = _resolve_ollama_model(model_name)
    if not chosen:
        return None, None
    hints = ', '.join(f"{x['category']} ({x['score']:.0%})" for x in top_three)
    top_hint = top_three[0]
    strong_hint = f"Strong ML Match: {top_hint['category']} ({top_hint['score']:.0%})\n" if top_hint['score'] >= 0.70 else ''
    payload = json.dumps(
        {
            'model': chosen,
            'stream': False,
            'format': 'json',
            'options': {'temperature': 0.1, 'num_ctx': 4096},
            'messages': [
                {
                    'role': 'user',
                    'content': (
                        f'{strong_hint}'
                        f'TF-IDF Reference Candidates: {hints}\n'
                        f'Complaint Text:\n{text[:6000]}'
                    ),
                }
            ],
        }
    ).encode('utf-8')
    try:
        req = urllib.request.Request(
            f'{OLLAMA_URL}/api/chat',
            data=payload,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body.get('message', {}).get('content', '').strip()
        if not content:
            return None, chosen
        parsed = json.loads(content)
        return (parsed if isinstance(parsed, dict) else None), chosen
    except Exception:
        return None, chosen


class Analyzer:
    def __init__(self):
        self.model = joblib.load(ROOT / 'model.joblib')
        self.nlp = None
        if spacy is not None:
            try:
                self.nlp = spacy.load('en_core_web_sm')
            except OSError:
                self.nlp = spacy.blank('en')
                self.nlp.add_pipe('sentencizer')

    def _sentences(self, text: str) -> list[str]:
        snippet = text[:100_000]
        if self.nlp is not None:
            return [s.text.strip() for s in self.nlp(snippet).sents if s.text.strip()]
        return [
            s.strip()
            for s in re.split(
                r'(?<=[.!?।])(?<!\bRs\.)(?<!\bNo\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)\s+|\n+',
                snippet,
            )
            if s.strip()
        ]

    def analyze(self, text: str, use_llm: bool = True, llm_model: str | None = None) -> dict:
        text = redact(text)
        fields = {}
        for k, p in PATTERNS.items():
            if k == 'Financial loss':
                continue
            raw_matches = re.findall(p, text)
            vals = []
            for item in raw_matches:
                val = next((g for g in item if g), '') if isinstance(item, tuple) else item
                val = val.strip()
                if k == 'Suspicious URLs':
                    val = val.rstrip('.,;:!?)\'"')
                if val and val not in vals:
                    vals.append(val)
            if k == 'IP addresses':
                vals = [v for v in vals if all(0 <= int(x) <= 255 for x in v.split('.'))]
            if vals:
                fields[k] = vals

        loss_items, financial_loss_total = calculate_financial_loss(text)
        if loss_items:
            fields['Financial loss'] = loss_items

        description = extract_description(text)
        indicators = list(dict.fromkeys(m.group().lower() for m in re.finditer(INDICATORS, description)))
        if not indicators:
            indicators = list(dict.fromkeys(m.group().lower() for m in re.finditer(INDICATORS, text)))

        probs = self.model.predict_proba([description])[0]
        order = probs.argsort()[::-1]
        top = [{'category': str(self.model.classes_[i]), 'score': round(float(probs[i]), 4)} for i in order[:3]]

        top1_score = float(probs[order[0]])
        top2_score = float(probs[order[1]])
        word_count = len(description.split())
        supported = word_count >= 5 and top1_score >= 0.35 and (top1_score - top2_score) >= 0.08 and bool(indicators)
        category = top[0]['category'] if supported else 'Unknown / Insufficient Information'

        secondary_attack = 'Not established'
        if supported:
            sec_cat = top[1]['category']
            sec_score = top2_score
            sec_pat = CATEGORY_INDICATORS.get(sec_cat)
            sec_hits = list(dict.fromkeys(m.group().lower() for m in re.finditer(sec_pat, description))) if sec_pat else []
            prim_pat = CATEGORY_INDICATORS.get(category)
            prim_hits = set(m.group().lower() for m in re.finditer(prim_pat, description)) if prim_pat else set()
            unique_sec_hits = [h for h in sec_hits if h not in prim_hits]
            if sec_score >= 0.12 or (sec_score >= 0.06 and len(unique_sec_hits) >= 2):
                hint = f' ({", ".join(unique_sec_hits[:3])})' if unique_sec_hits else ''
                secondary_attack = f'{sec_cat} ({sec_score:.1%}){hint}'

        artifact_values = [
            v
            for key in ('Suspicious URLs', 'UPI IDs', 'Transaction IDs and UTR numbers', 'Financial loss', 'IP addresses', 'Phone numbers')
            for v in fields.get(key, [])
        ]
        proof_sentences = []
        seen_sentences = set()
        for src in (description, text):
            for sent in self._sentences(src):
                if sent in seen_sentences:
                    continue
                matched_terms = list(dict.fromkeys(m.group() for m in re.finditer(INDICATORS, sent)))
                matched_amounts = [m.group(0).strip() for m in _AMOUNT_RE.finditer(sent)]
                matched_artifacts = [a for a in artifact_values if a in sent] + matched_amounts
                terms = []
                seen_lower = set()
                for t in matched_terms + matched_artifacts:
                    tl = t.lower()
                    if tl not in seen_lower:
                        seen_lower.add(tl)
                        terms.append(t)
                if terms:
                    seen_sentences.add(sent)
                    proof_sentences.append({'sentence': sent, 'terms': terms})
                    if len(proof_sentences) >= 6:
                        break
            if proof_sentences:
                break

        llm_summary = ''
        llm_explanation = ''
        llm_used = None
        display_score = top[0]['score']
        if use_llm and word_count >= 5:
            llm_data, llm_used = _ollama_semantic_triage(
                text,
                top,
                model_name=llm_model,
            )
            if llm_data:
                llm_summary = str(llm_data.get('summary') or '').strip()
                llm_explanation = str(llm_data.get('explanation') or '').strip()
                all_sents = self._sentences(description) + [s for s in self._sentences(text) if s not in self._sentences(description)]
                llm_proofs = []
                for item in llm_data.get('proof') or []:
                    if not isinstance(item, dict):
                        continue
                    cand_sent = str(item.get('sentence') or '').strip()
                    if not cand_sent:
                        continue
                    # Ground every LLM sentence to verbatim text in the complaint
                    matched_sent = next(
                        (s for s in all_sents if cand_sent == s or cand_sent in s or s in cand_sent),
                        cand_sent if cand_sent in text else None,
                    )
                    if not matched_sent:
                        continue
                    raw_terms = [str(t).strip() for t in (item.get('terms') or []) if str(t).strip() and str(t).strip().lower() in matched_sent.lower()]
                    reason = str(item.get('reason') or '').strip()
                    existing = next((p for p in proof_sentences if p['sentence'] == matched_sent), None)
                    merged_terms = list((existing or {}).get('terms', []))
                    seen_l = {t.lower() for t in merged_terms}
                    for t in raw_terms:
                        if t.lower() not in seen_l:
                            seen_l.add(t.lower())
                            merged_terms.append(t)
                    entry = {'sentence': matched_sent, 'terms': merged_terms or raw_terms}
                    if reason:
                        entry['reason'] = reason
                    llm_proofs.append(entry)
                if llm_proofs:
                    # Keep LLM-ranked semantic proofs first, then append any unique regex/artifact proofs
                    llm_sents = {p['sentence'] for p in llm_proofs}
                    proof_sentences = (llm_proofs + [p for p in proof_sentences if p['sentence'] not in llm_sents])[:6]

                # Let the fine-tuned LLM classify primary & secondary attacks when valid
                llm_primary = _normalize_category(llm_data.get('primary_attack'))
                try:
                    raw_conf = float(llm_data.get('confidence', 0.0))
                except (TypeError, ValueError):
                    raw_conf = 0.0
                llm_conf = max(0.0, min(0.99, raw_conf))

                ml_strong = supported and top1_score >= 0.70 and (top1_score - top2_score) >= 0.25

                if llm_primary == 'Unknown / Insufficient Information' and not ml_strong:
                    category = 'Unknown / Insufficient Information'
                    supported = False
                    secondary_attack = 'Not established'
                    if llm_conf > 0:
                        display_score = round(min(llm_conf, 0.34), 4)
                elif ml_strong:
                    # High-confidence trained ML classifier (e.g. EN/TE/HI) leads; LLM adds secondary vector, proof, & summary
                    category = top[0]['category']
                    display_score = round(max(top1_score, llm_conf if llm_primary == category else top1_score), 4)
                    top[0]['score'] = display_score
                    llm_sec = _normalize_category(llm_data.get('secondary_attack'))
                    if llm_sec in ALLOWED_CATEGORIES and llm_sec != category:
                        sec_prob = next((float(probs[i]) for i, c in enumerate(self.model.classes_) if str(c) == llm_sec), 0.0)
                        secondary_attack = f'{llm_sec} ({sec_prob:.1%})' if sec_prob >= 0.05 else f'{llm_sec} (AI detected)'
                elif llm_primary in ALLOWED_CATEGORIES:
                    # When TF-IDF ML is uncertain (e.g. Hinglish, Tenglish, implicit or mixed text), let LLM classify
                    category = llm_primary
                    has_evidence = bool(proof_sentences or indicators or llm_conf >= 0.65)
                    supported = has_evidence
                    ml_prob_for_primary = next((float(probs[i]) for i, c in enumerate(self.model.classes_) if str(c) == llm_primary), 0.0)
                    if llm_primary == top[0]['category']:
                        display_score = round(max(top1_score, llm_conf or top1_score), 4)
                    else:
                        display_score = round(max(llm_conf, ml_prob_for_primary, 0.65), 4)
                    if top[0]['category'] != llm_primary:
                        others = [x for x in top if x['category'] != llm_primary]
                        top = [{'category': llm_primary, 'score': display_score}] + others[:2]
                    else:
                        top[0]['score'] = display_score

                    llm_sec = _normalize_category(llm_data.get('secondary_attack'))
                    if llm_sec in ALLOWED_CATEGORIES and llm_sec != category:
                        sec_prob = next((float(probs[i]) for i, c in enumerate(self.model.classes_) if str(c) == llm_sec), 0.0)
                        secondary_attack = f'{llm_sec} ({sec_prob:.1%})' if sec_prob >= 0.05 else f'{llm_sec} (AI detected)'
                    elif str(llm_data.get('secondary_attack') or '').strip().lower() in ('none', 'not established', ''):
                        secondary_attack = 'Not established'

        evidence = [p['sentence'] for p in proof_sentences]

        actions = list(CATEGORY_ACTIONS.get(category, [])) + [
            'Preserve messages, call logs, receipts, and screenshots; avoid clicking unverified links.',
            'Report suspected cybercrime or financial fraud promptly to your bank, helpline 1930, or cybercrime.gov.in.',
        ]

        if llm_explanation and (supported or llm_used):
            explanation = llm_explanation
        elif supported:
            explanation = (
                f'Classified as {category} ({display_score:.1%}) based on extracted proof phrases: '
                f'{", ".join(indicators[:6])}.'
            )
        else:
            reasons = []
            if word_count < 5:
                reasons.append('description is too short')
            if top1_score < 0.35 or (top1_score - top2_score) < 0.08:
                reasons.append('model confidence or margin is too low')
            if not indicators and not proof_sentences:
                reasons.append('no cyberattack proof indicators were matched')
            explanation = (
                f'Insufficient proof for reliable classification ({"; ".join(reasons)}). '
                'Provide more incident details or edit the extracted text.'
            )

        if not llm_summary:
            llm_summary = (
                f'{category} complaint involving {", ".join(indicators[:4])}.'
                if supported and indicators
                else (evidence[0] if evidence else description[:240])
            )

        return dict(
            category=category,
            score=display_score,
            supported=supported,
            financial_loss=financial_loss_total,
            summary=llm_summary,
            llm_model=llm_used,
            top_three=top,
            information=fields,
            indicators=indicators,
            proof=proof_sentences,
            evidence=evidence,
            explanation=explanation,
            secondary_attack=secondary_attack,
            actions=actions,
            extracted_text=text,
        )
