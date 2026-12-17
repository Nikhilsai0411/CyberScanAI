import json
import random
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).parent

# Disjoint scenario families per category:
# indices 0..13 -> train (14), 14..17 -> validation (4), 18..21 -> test (4)
SCENARIOS = {
    'Phishing': [
        'An email impersonated our bank and linked to a counterfeit login page',
        'A fraudulent email requested mailbox credentials through a fake portal',
        'A spoofed invoice email directed me to a credential harvesting website',
        'A message in my inbox claimed my password expired and offered a fake sign-in',
        'An email pretending to be IT support collected my login details',
        'A deceptive email link opened a cloned webmail authentication form',
        'I received a fake Microsoft security alert email asking me to verify my account on a lookalike domain',
        'A spoofed HR email with a PDF link redirected to an Office 365 login clone',
        'An email claiming to be from income tax refund department asked me to enter netbanking details on a bogus site',
        'A fake PayPal suspension email tricked me into entering my username and password on a phishing URL',
        'Someone sent an email disguised as my university portal requesting SSO login verification',
        'A cloned courier email asked me to log into a fake customs portal to confirm my email credentials',
        'An email warning about unauthorized card activity led to a spoofed banking webpage asking for card PIN and password',
        'A deceptive email newsletter contained a link to a fake corporate VPN sign-in page',
        'An email claiming my cloud storage was full sent me to a fraudulent sign-in page',
        'A phishing email posing as a government subsidy portal captured my internet banking credentials',
        'I clicked a link in a spoofed utility bill email that opened a fake login screen',
        'An email impersonating customer care asked me to re-authenticate on an unofficial web link',
        'A fake DocuSign notification email redirected me to a credential stealing website',
        'An email pretending to be from my credit card issuer asked me to validate login details via a spoofed hyperlink',
        'A fraudulent payroll update email lured me into typing my work password on a lookalike website',
        'A spoofed banking email warned of account closure and linked to a counterfeit sign-in portal',
    ],
    'Smishing': [
        'An SMS claimed KYC verification was due and linked to a fake bank page',
        'A text message about a parcel requested payment through a fraudulent link',
        'A mobile text offered a tax refund and requested an OTP on a fake website',
        'A fraudulent SMS threatened SIM suspension unless I visited a link',
        'A text message about unpaid tolls directed me to a counterfeit payment site',
        'An SMS promised reward points and asked me to enter banking credentials',
        'I received a text message claiming my electricity connection would be disconnected tonight unless I clicked a link',
        'An SMS alert pretending to be India Post asked me to update my address via a shortened URL',
        'A fake bank SMS warned my debit card was blocked and told me to open a link to reactivate it',
        'A text message offering instant cashback directed me to a bogus wallet verification form',
        'Someone sent an SMS saying my PAN card needed immediate linking through an unknown web link',
        'A fraudulent mobile message claimed a traffic challan was pending and linked to a fake payment portal',
        'An SMS from an unknown sender claimed my KYC expired and asked me to click a bit.ly link',
        'A deceptive text message promised a lottery prize if I opened a verification link on my phone',
        'A mobile SMS posing as a telecom provider warned my number would deactivate without clicking a link',
        'An SMS about a failed courier delivery asked me to pay a small redelivery fee on a fake site',
        'A text message impersonating my bank asked me to submit an OTP on a linked mobile webpage',
        'I got an SMS saying my netbanking was suspended and directing me to an unofficial web address',
        'A fake gas connection SMS threatened disconnection and linked to a fraudulent verification portal',
        'An SMS offering loyalty points redemption led to a phishing page asking for card details',
        'A mobile text pretending to be customs clearance requested small charges through a fake URL',
        'A deceptive SMS alert claimed suspicious login and told me to verify via a text hyperlink',
    ],
    'Vishing': [
        'A caller pretending to be bank support asked me to disclose an OTP',
        'Someone phoned claiming to be police and demanded a transfer',
        'A voice call from fake technical support requested remote access',
        'A telephone caller impersonated a card officer and requested my PIN',
        'A fraudulent customer service caller persuaded me to reveal verification codes',
        'A person on a phone call claimed my account was frozen and demanded payment',
        'A scammer called pretending to be customs officials and threatened digital arrest unless I paid',
        'Someone telephoned posing as CBI cyber cell and coerced me into transferring money for verification',
        'A caller claiming to be from credit card division tricked me into sharing my CVV and OTP over the phone',
        'A fake telecom executive called saying my SIM would be blocked and asked me to dial a forwarding code',
        'An impostor phoned claiming to be an insurance agent and got my bank OTP on the call',
        'A voice call from someone impersonating courier staff asked me to install AnyDesk on my phone',
        'A person called pretending to be RBI compliance and demanded a security transfer to avoid legal action',
        'A scam caller posed as hotel customer care and asked me to read out the verification code sent to my phone',
        'Someone phoned claiming a relative was arrested and demanded an urgent ransom transfer over the call',
        'A caller claiming to be bank fraud desk asked me to confirm my card expiry and OTP verbally',
        'A fraudulent phone caller posing as electricity board staff instructed me to share screen access',
        'Someone on a voice call impersonated my HR manager and asked for an urgent wire transfer',
        'A caller pretending to be tax enforcement threatened a warrant unless I paid immediately',
        'A fake airline support agent on the phone persuaded me to read my bank verification OTP aloud',
        'A telephone scammer impersonated a wallet support representative and asked for my security PIN',
        'A person phoned claiming my parcel contained illegal items and demanded money on the call',
    ],
    'Ransomware': [
        'My files were encrypted and a ransom note demanded cryptocurrency',
        'A malicious program locked documents and demanded money for decryption',
        'Shared folders became unreadable and attackers offered a paid recovery key',
        'A ransom message appeared after all office files changed extensions',
        'An extortion note demanded payment to unlock encrypted backups',
        'The computer displayed a ransom demand and inaccessible encrypted photos',
        'All files on our office server were renamed with a locked extension and a README demanded Bitcoin',
        'Attacking software encrypted our accounting database and threatened to leak data unless paid',
        'My laptop wallpaper changed to a warning demanding Monero to decrypt my personal folders',
        'Network drives became inaccessible and every folder contained a ransom payment instruction file',
        'A double extortion attack encrypted company workstations and demanded payment for a decryption tool',
        'After opening an attachment all PDFs and spreadsheets got encrypted with a ransom demand',
        'Backup volumes were wiped and local files were locked with a contact email for a decryptor key',
        'Our clinic computer system froze and showed a screen demanding cryptocurrency to unlock patient records',
        'Workstation files turned unreadable overnight and an attacker demanded ransom via a Tor link',
        'A ransomware payload locked our shared NAS storage and asked for payment within 48 hours',
        'Every document on my PC gained an unknown encrypted suffix and a text file demanded ransom',
        'Attackers encrypted our server snapshots and demanded money for the recovery key',
        'My external hard drive files were scrambled and a ransom note requested Bitcoin transfer',
        'Corporate laptops displayed an encryption alert demanding cryptocurrency to restore access',
        'A locker virus encrypted family videos and presented an extortion payment page',
        'Files on our Windows machine were encrypted and attackers asked for payment to unlock them',
    ],
    'Malware Infection': [
        'An unknown executable installed spyware and monitored my computer',
        'A downloaded application created unauthorized background processes',
        'An infected attachment installed a trojan that collected browser data',
        'Antivirus detected a malicious program after installing unofficial software',
        'A suspicious APK installed spyware and accessed contacts',
        'A compromised installer introduced a keylogger onto my laptop',
        'I downloaded a cracked software tool and a trojan began stealing saved passwords and cookies',
        'A malicious APK sent on WhatsApp gained device admin rights and read my incoming SMS OTPs',
        'Strange popups and high CPU usage started after running an unknown script from a website',
        'An infostealer malware infected my PC and exfiltrated crypto wallet keys and browser autofill',
        'My Android phone began overheating and sending background data after installing a fake banking APK',
        'Windows Defender flagged a remote access trojan hidden inside a downloaded ZIP archive',
        'A spyware app disguised as a courier tracker recorded my screen and keystrokes',
        'After installing a browser extension my computer started running hidden crypto mining processes',
        'An infected macro document dropped a backdoor executable into my startup folder',
        'Unknown apps kept installing themselves on my phone after I sideloaded an APK file',
        'A banking trojan infected my laptop and injected fake overlays into my browser session',
        'Security scan found keylogging software installed via a spoofed PDF viewer update',
        'My device was infected with adware and malicious root certificates after a software download',
        'A trojan downloader created scheduled tasks and disabled my antivirus protection',
        'Spyware on my smartphone forwarded call logs and text messages to an unknown server',
        'An unofficial game mod installed malicious spyware that captured my screenshots',
    ],
    'Identity Theft': [
        'Someone used my identity documents to open a loan without permission',
        'An impostor created a profile using my name and photograph',
        'My stolen personal details were used to register a new SIM',
        'A stranger applied for credit using my identification documents',
        'Someone impersonated me using copied identity records',
        'A fraudulent account was registered with my personal identity details',
        'A fraudster misused my PAN and Aadhaar details to take out an instant personal loan in my name',
        'Someone opened a credit card using my stolen SSN and billing address without my knowledge',
        'My passport copy and photograph were used by an unknown person to rent property and open bank accounts',
        'I discovered unknown loan inquiries on my credit report opened with my identity documents',
        'Someone forged my ID proofs to activate mobile connections and commit fraud under my name',
        'A stranger created fake social accounts with my name and ID to solicit money from friends',
        'My tax filing was rejected because an attacker filed a return using my stolen personal identification',
        'Someone used my leaked KYC documents to open a demat and trading account without consent',
        'I received collection notices for purchases made on a buy-now-pay-later account opened with my ID',
        'An unknown person cloned my driving license details to register a business entity illegally',
        'My Aadhaar and biometric details were misused to open an unauthorized payment wallet',
        'A scammer impersonated my identity with stolen government ID scans to apply for financing',
        'Credit bureau alerts showed three new loans sanctioned using my leaked personal identity details',
        'Someone used my employee ID card photo and personal records to obtain credit without authorization',
        'A fake bank account was opened in another city using copies of my identity documents',
        'My personal identification number was stolen and used to apply for multiple credit cards',
    ],
    'Account Takeover': [
        'Someone logged into my existing account and changed the recovery email',
        'My social media account was hijacked and the password was changed',
        'Unauthorized sessions appeared and I lost access to my mailbox',
        'An intruder changed my account recovery settings and locked me out',
        'My existing profile sent messages without my permission after a login alert',
        'An attacker gained control of my account and replaced its authentication details',
        'Someone broke into my Instagram account, enabled two-factor authentication, and locked me out',
        'My Gmail password and recovery phone number were altered from an unrecognized IP address',
        'An attacker hijacked my WhatsApp account and started messaging my contacts asking for money',
        'I got a login notification from another country and then could no longer sign into my account',
        'Unauthorized logins accessed my bank portal and changed my registered mobile number and email',
        'My Facebook page was taken over by an intruder who removed me as administrator',
        'Someone compromised my cloud email account and set up hidden forwarding rules',
        'An attacker hijacked my LinkedIn profile and changed the primary email and password',
        'My gaming account credentials were altered by an unauthorized user who took over the profile',
        'Someone accessed my existing netbanking profile, reset the login password, and locked me out',
        'My YouTube channel was hijacked after an unauthorized login and its brand details were replaced',
        'An intruder logged into my Telegram account from an unknown device and terminated my session',
        'I lost control of my primary email account after someone bypassed login and changed recovery options',
        'My Twitter account started posting spam links after an unauthorized takeover of my login',
        'Someone hijacked my Amazon account, changed the password, and placed orders using saved settings',
        'Unauthorized device sessions appeared on my account and the attacker revoked my access',
    ],
    'UPI Fraud': [
        'A UPI collect request tricked me into authorizing a debit',
        'A fake buyer sent a QR code and my UPI balance decreased',
        'A payment scammer asked me to approve a UPI request to receive money',
        'I scanned a fraudulent payment QR code and authorized a transfer',
        'A stranger misrepresented a UPI collect transaction as a refund',
        'A deceptive payment request in my UPI app caused an unauthorized loss',
        'A buyer on a classifieds site sent a QR code claiming I needed to scan it and enter my UPI PIN to receive payment',
        'I approved a collect request on PhonePe thinking it would credit a refund, and money was debited',
        'A scammer sent a Google Pay payment request disguised as cashback and drained my bank balance',
        'I scanned a Paytm QR code to receive an advance and money was deducted from my UPI account',
        'Someone tricked me into entering my UPI PIN on a collect notification to claim a prize',
        'A fake merchant sent a UPI link that debited money immediately when I authorized it',
        'An impostor promised to pay for used furniture by sending a QR code that deducted funds instead',
        'A fraudster sent repeated UPI collect requests labeled refund approved until I authorized one',
        'My account was debited after I scanned a fraudulent QR code shared on WhatsApp for receiving money',
        'A scammer posing as a renter sent a UPI collect request claiming it was a token deposit credit',
        'I clicked a UPI deep link to get a refund and entered my PIN, resulting in an unauthorized debit',
        'A deceptive BHIM UPI collect request tricked me into transferring money instead of receiving it',
        'Someone sent a fake payment screenshot and asked me to scan a QR code to verify my UPI ID',
        'I entered my UPI PIN after scanning a buyer QR code and lost money from my linked bank account',
        'A fraudster misled me into approving an autopay UPI mandate instead of a one-time receipt',
        'An unknown person sent a UPI collect request for refund settlement that debited my account',
    ],
    'Investment Fraud': [
        'A fake trading platform promised guaranteed returns and blocked withdrawals',
        'A fraudulent investment adviser persuaded me to deposit money into a scheme',
        'A cryptocurrency investment group displayed fabricated profits',
        'A bogus stock trading application demanded fees to release earnings',
        'An investment promoter promised unusually high returns and disappeared',
        'A fake brokerage showed imaginary gains but refused withdrawal requests',
        'A Telegram crypto signals group convinced me to invest in a fake exchange that froze my funds',
        'I deposited money into a fraudulent forex trading app that asked for tax fees before allowing withdrawal',
        'An online mentor lured me into a bogus IPO and stock scheme promising 30 percent monthly returns',
        'A fake crypto mining pool showed growing profits on a dashboard but blocked all withdrawals',
        'A pig-butchering scammer built trust online and directed me to deposit USDT into a rigged trading website',
        'A bogus wealth management scheme promised risk-free returns and stopped responding after deposits',
        'I invested through a cloned brokerage app whose customer service demanded a withdrawal clearance fee',
        'A WhatsApp stock tips group pushed me to fund an unregulated trading portal that vanished',
        'A Ponzi investment scheme paid small initial returns then blocked withdrawals when I invested more',
        'A fake Bitcoin arbitrage platform displayed fabricated wallet balances and asked for deposit fees',
        'An unauthorized investment company collected funds for gold trading and refused to return principal',
        'A fraudulent trading website manipulated charts to show profits and demanded margin top-ups to withdraw',
        'I transferred savings to an online crypto investment broker that locked my account upon withdrawal request',
        'A fake mutual fund advisory scheme promised guaranteed double returns and disappeared with deposits',
        'A bogus binary options app refused withdrawal and demanded an additional verification deposit',
        'Scammers running a fake institutional trading app blocked payouts after collecting large investments',
    ],
    'Job Fraud': [
        'A fake recruiter demanded a registration fee for employment',
        'An alleged employer requested money for a job offer letter',
        'A fraudulent work from home scheme demanded a training deposit',
        'A recruitment agent collected an interview fee and disappeared',
        'A bogus company offered employment after an advance payment',
        'A fake hiring manager demanded a security deposit before joining',
        'A part-time task scam on Telegram paid small amounts for liking videos then demanded prepaid task deposits',
        'A fake airline recruitment agency charged me processing and uniform fees for a non-existent job',
        'An online data entry job offer required a refundable registration fee and blocked me after payment',
        'Someone posing as an HR executive sent a fake offer letter and demanded laptop security charges',
        'A fraudulent overseas job consultant took visa and medical fees for a bogus employment contract',
        'A work-from-home product review task scheme trapped me into depositing money to unlock higher commissions',
        'A bogus recruitment portal charged verification and background check fees without any real vacancy',
        'An alleged remote job recruiter asked me to pay for training software before onboarding',
        'Scammers offering hotel rating tasks required escalating merchant deposits to withdraw earnings',
        'A fake campus placement agent collected documentation and registration fees and vanished',
        'An impostor recruiter impersonated a known IT firm and demanded a refundable deposit for an interview',
        'A fraudulent freelancing platform required an activation fee to release promised project payouts',
        'Someone offered a government clerk job in exchange for an advance processing payment',
        'A fake job consultancy asked me to transfer caution money for an offer letter that turned out bogus',
        'An online typing job scam demanded security fees before releasing fake salary credits',
        'A deceptive recruiter promised guaranteed remote employment after paying an onboarding fee',
    ],
    'Online Shopping Fraud': [
        'An online seller accepted payment but never delivered the product',
        'A counterfeit shopping website collected money for goods that never arrived',
        'A marketplace merchant disappeared after receiving an advance for a phone',
        'An online store supplied a fake tracking number after payment',
        'A fraudulent seller advertised discounted appliances and failed to ship them',
        'An e-commerce listing took my payment and the merchant blocked contact',
        'I paid in advance for a smartphone advertised on Instagram and the seller blocked my number without shipping',
        'A fake online clothing store took card payment and never sent an order confirmation or parcel',
        'An OLX seller collected advance delivery charges for a laptop and stopped answering calls',
        'I ordered electronics from a social media ad website that shipped an empty box and refused refund',
        'A bogus online furniture store took full payment and shut down its website without delivery',
        'A merchant on a classifieds marketplace took booking money for a camera and disappeared',
        'I bought discounted shoes from a fake e-commerce website that provided an invalid courier tracking ID',
        'An online pet seller collected transport and booking fees and never delivered anything',
        'A fraudulent Instagram boutique took payment for outfits and blocked me when I asked for tracking',
        'An online electronics portal accepted prepaid payment and never dispatched the television',
        'A fake ticket reseller took payment for concert passes online and vanished without sending tickets',
        'I paid for wholesale goods from an online supplier who stopped responding after receiving the advance',
        'A counterfeit online store charged my account for branded headphones that were never shipped',
        'An e-commerce scammer sent a fake courier receipt after collecting advance payment for a bike',
        'A fraudulent seller listed cheap laptops online, collected payment, and deleted the listing',
        'I purchased items on a deceptive shopping website that took the money and never delivered the order',
    ],
    'Sextortion': [
        'Someone threatened to publish intimate images unless I paid money',
        'An online contact blackmailed me with a private video',
        'A stranger demanded payment to avoid sharing intimate photographs',
        'A blackmailer threatened to send private sexual recordings to my contacts',
        'An extortionist used intimate screenshots to demand money',
        'A person threatened to distribute private explicit material unless paid',
        'A stranger on video call recorded an explicit clip and threatened to send it to my family unless I paid',
        'Someone morphed my photos into nude images and blackmailed me for money to stop posting them',
        'An online acquaintance threatened to upload private intimate videos on social media unless paid ransom',
        'A blackmailer sent screenshots of my followers list and threatened to leak explicit content if I refused to pay',
        'Someone on a dating app coerced me onto a video call, recorded it, and demanded money for deletion',
        'An extortionist emailed claiming they hacked my webcam and demanded payment to keep private videos secret',
        'A perpetrator threatened to share intimate chat photos with my employer unless I transferred money',
        'I received WhatsApp messages threatening to publish private nude clips unless I paid immediately',
        'A scammer recorded a fake video call and demanded hush money not to release explicit screenshots',
        'Someone threatened to forward private explicit photographs to all my Instagram contacts unless paid',
        'An online blackmailer used stolen intimate selfies to extort repeated payments from me',
        'A stranger threatened to post morphed explicit videos of me online unless I sent money',
        'Someone demanded cryptocurrency under threat of distributing recorded private sexual video',
        'A blackmailer contacted me with private explicit pictures and demanded cash to delete them',
        'An online predator threatened to ruin my reputation by leaking intimate photos unless paid',
        'A person used compromised private videos to blackmail me for money',
    ],
}

MULTILINGUAL_SCENARIOS = {
    'Phishing': {
        'te': [
            'బ్యాంక్ పేరుతో నకిలీ ఈమెయిల్ వచ్చి నకిలీ లాగిన్ పేజీ లింక్ ద్వారా నా పాస్‌వర్డ్ తీసుకున్నారు',
            'నకిలీ ఈమెయిల్ ఇన్వాయిస్ లింక్ తెరిచి నా మెయిల్ యూజర్‌నేమ్ మరియు పాస్‌వర్డ్ దొంగిలించారు',
            'ఐటీ సపోర్ట్ అని నటిస్తూ వచ్చిన ఈమెయిల్ లోని నకిలీ పోర్టల్‌లో నా లాగిన్ వివరాలు తీసుకున్నారు',
            'పాస్‌వర్డ్ గడువు ముగిసిందని నకిలీ ఈమెయిల్ పంపి క్లోన్ చేసిన వెబ్‌మెయిల్ పేజీలో సైన్ ఇన్ చేయించారు',
            'క్రెడిట్ కార్డ్ భద్రత పేరుతో నకిలీ ఈమెయిల్ లింక్ పంపి నా నెట్‌బ్యాంకింగ్ వివరాలు దోచారు',
            'బ్యాంక్ ఖాతా మూసివేస్తామని నకిలీ ఈమెయిల్‌లో ఉన్న లింక్ ద్వారా నా లాగిన్ క్రెడెన్షియల్స్ సేకరించారు',
        ],
        'hi': [
            'बैंक के नाम से नकली ईमेल आया और फर्जी लॉगिन पेज के लिंक पर मेरे पासवर्ड चोरी कर लिए गए',
            'स्पूफ्ड ईमेल इनवॉइस के लिंक ने मुझे एक नकली वेबसाइट पर भेजकर मेरे मेल क्रेडेंशियल चुरा लिए',
            'आईटी सपोर्ट बनकर आए ईमेल में दिए गए फर्जी पोर्टल पर मेरी लॉगिन जानकारी ले ली गई',
            'पासवर्ड एक्सपायर होने का नकली ईमेल भेजकर क्लोन वेबमेल पेज पर साइन इन करवाया गया',
            'क्रेडिट कार्ड वेरिफिकेशन के फर्जी ईमेल लिंक से मेरी नेटबैंकिंग लॉगिन डिटेल्स चुरा ली गईं',
            'खाता बंद होने की चेतावनी वाले नकली ईमेल में दिए लिंक से मेरे लॉगिन क्रेडेंशियल ले लिए गए',
        ],
    },
    'Smishing': {
        'te': [
            'కేవైసీ అప్‌డేట్ చేయాలని నకిలీ ఎస్ఎంఎస్ వచ్చి అందులోని లింక్ ద్వారా బ్యాంక్ పేజీకి తీసుకెళ్లారు',
            'పార్శిల్ డెలివరీ కోసం ఫీజు చెల్లించాలని మొబైల్ టెక్స్ట్ మెసేజ్‌లో నకిలీ లింక్ పంపారు',
            'విద్యుత్ బిల్లు కట్టకపోతే కనెక్షన్ కట్ అవుతుందని ఎస్ఎంఎస్ లింక్ ద్వారా మోసం చేశారు',
            'సిమ్ కార్డ్ బ్లాక్ అవుతుందని నకిలీ ఎస్ఎంఎస్ పంపి లింక్ ఓపెన్ చేసి ఓటీపీ ఇవ్వమన్నారు',
            'రివార్డ్ పాయింట్లు వస్తాయని టెక్స్ట్ మెసేజ్‌లో నకిలీ బ్యాంక్ లింక్ పంపి కార్డు వివరాలు తీసుకున్నారు',
            'ప్యాన్ కార్డు లింక్ చేయాలని వచ్చిన నకిలీ ఎస్ఎంఎస్ లింక్ ద్వారా నా ఖాతా వివరాలు తీసుకున్నారు',
        ],
        'hi': [
            'केवाईसी अपडेट करने का नकली एसएमएस आया और फर्जी बैंक लिंक खोलने को कहा गया',
            'पार्सल डिलीवरी शुल्क के नाम पर मोबाइल टेक्स्ट मैसेज में फर्जी भुगतान लिंक भेजा गया',
            'बिजली कनेक्शन कटने की धमकी वाले एसएमएस में दिए नकली लिंक से धोखाधड़ी हुई',
            'सिम कार्ड बंद होने का फर्जी एसएमएस भेजकर लिंक पर ओटीपी डालने के लिए कहा गया',
            'रिवॉर्ड पॉइंट रिडीम करने के नाम पर टेक्स्ट मैसेज में फर्जी बैंकिंग लिंक भेजा गया',
            'पैन कार्ड लिंक करने का नकली एसएमएस भेजकर अनजान लिंक पर बैंकिंग जानकारी मांगी गई',
        ],
    },
    'Vishing': {
        'te': [
            'బ్యాంక్ ప్రతినిధి అని చెప్పి ఫోన్ కాల్ చేసి నా ఓటీపీ అడిగి మోసం చేశారు',
            'పోలీస్ అధికారి అని ఫోన్ చేసి డిజిటల్ అరెస్ట్ పేరుతో బెదిరించి డబ్బు పంపమన్నారు',
            'కస్టమర్ కేర్ నుండి కాల్ చేస్తున్నామని నమ్మించి ఎనీడెస్క్ రిమోట్ యాక్సెస్ ఇన్‌స్టాల్ చేయించారు',
            'క్రెడిట్ కార్డు ఆఫీసర్ అని ఫోన్ చేసి నా పిన్ మరియు సీవీవీ చెప్పమని మోసం చేశారు',
            'కస్టమ్స్ అధికారి అని ఫోన్ కాల్ లో బెదిరించి వెంటనే డబ్బు బదిలీ చేయాలని ఒత్తిడి చేశారు',
            'బ్యాంక్ ఖాతా ఫ్రీజ్ అయిందని ఫోన్ కాల్ లో చెప్పి వెరిఫికేషన్ కోడ్ అడిగారు',
        ],
        'hi': [
            'बैंक सपोर्ट बनकर फोन कॉल करने वाले ने मुझसे ओटीपी पूछकर धोखाधड़ी की',
            'पुलिस अधिकारी बनकर कॉल किया और डिजिटल अरेस्ट की धमकी देकर पैसे ट्रांसफर करवाए',
            'फर्जी कस्टमर केयर कॉलर ने फोन पर एनीडेस्क रिमोट एक्सेस ऐप इंस्टॉल करवाया',
            'क्रेडिट कार्ड ऑफिसर बनकर फोन कॉल पर मेरा पिन और सीवीवी पूछ लिया',
            'कस्टम्स अधिकारी बनकर कॉल पर डराया और तुरंत पैसे भेजने की मांग की',
            'खाता फ्रीज होने का झांसा देकर फोन कॉलर ने सत्यापन कोड और ओटीपी पूछ लिया',
        ],
    },
    'Ransomware': {
        'te': [
            'నా కంప్యూటర్ లోని ఫైళ్లు అన్నీ ఎన్‌క్రిప్ట్ అయి అన్‌లాక్ చేయడానికి క్రిప్టోకరెన్సీ రాన్సమ్ అడిగారు',
            'మా ఆఫీస్ సర్వర్ లోని డాక్యుమెంట్లు లాక్ అయి డిక్రిప్షన్ కీ కోసం బిట్‌కాయిన్ డిమాండ్ చేశారు',
            'మా కంప్యూటర్ స్క్రీన్ పై రాన్సమ్ నోట్ కనిపించి ఫైళ్లు తిరిగి ఇవ్వడానికి డబ్బు అడిగారు',
            'షేర్ చేసిన ఫోల్డర్లలోని ఫైళ్ల ఎక్స్‌టెన్షన్లు మారి ఎన్‌క్రిప్ట్ అయిన డేటాకు రాన్సమ్ అడిగారు',
            'ఫోటోలు మరియు బ్యాకప్‌లు అన్నీ లాక్ చేసి అన్‌లాక్ చేయడానికి డబ్బు చెల్లించాలని బెదిరించారు',
            'మా ల్యాప్‌టాప్ ఫైళ్లు ఎన్‌క్రిప్ట్ చేసి డిక్రిప్టర్ కోసం క్రిప్టో చెల్లింపు అడిగారు',
        ],
        'hi': [
            'मेरे कंप्यूटर की सभी फाइलें एन्क्रिप्ट हो गईं और अनलॉक करने के लिए क्रिप्टोकरेंसी फिरौती मांगी गई',
            'ऑफिस सर्वर के दस्तावेज लॉक हो गए और डिक्रिप्शन की के लिए बिटकॉइन रैंसम मांगा गया',
            'कंप्यूटर स्क्रीन पर रैंसम नोट दिखा जिसमें फाइलें खोलने के लिए पैसे मांगे गए थे',
            'शेयर्ड फोल्डर की फाइलों के एक्सटेंशन बदल गए और डेटा अनलॉक करने के लिए फिरौती मांगी गई',
            'सभी बैकअप और फोटो एन्क्रिप्ट करके डिक्रिप्ट करने के लिए भुगतान की धमकी दी गई',
            'लैपटॉप सिस्टम लॉक करके फिरौती का संदेश दिखाया गया और क्रिप्टो मांगा गया',
        ],
    },
    'Malware Infection': {
        'te': [
            'వాట్సాప్‌లో వచ్చిన నకిలీ ఏపీకే ఫైల్ ఇన్‌స్టాల్ చేశాక స్పైవేర్ నా ఫోన్ సందేశాలు దొంగిలించింది',
            'అనధికారిక సాఫ్ట్‌వేర్ డౌన్‌లోడ్ చేశాక ట్రోజన్ వైరస్ నా ల్యాప్‌టాప్ పాస్‌వర్డ్‌లు సేకరించింది',
            'తెలియని యాప్ ఇన్‌స్టాల్ చేసిన తర్వాత బ్యాక్‌గ్రౌండ్‌లో మాల్వేర్ నడుస్తూ డేటా పంపుతోంది',
            'కంప్యూటర్‌లో కీలాగర్ మాల్వేర్ చేరి నా బ్రౌజర్ వివరాలు మరియు టైపింగ్ రికార్డ్ చేస్తోంది',
            'అటాచ్‌మెంట్ తెరిచాక యాంటీవైరస్ ప్రమాదకరమైన ట్రోజన్ ప్రోగ్రామ్ ఉన్నట్లు గుర్తించింది',
            'నకిలీ బ్యాంకింగ్ ఏపీకే వల్ల నా ఫోన్‌లో స్పైవేర్ ఇన్‌స్టాల్ అయి కాంటాక్టులు చదువుతోంది',
        ],
        'hi': [
            'व्हाट्सएप पर आए अनजान एपीके को इंस्टॉल करने के बाद स्पाइवेयर मेरे संदेश चुराने लगा',
            'अनौपचारिक सॉफ्टवेयर डाउनलोड करने पर ट्रोजन मालवेयर ने मेरे ब्राउजर पासवर्ड चुरा लिए',
            'अज्ञात ऐप इंस्टॉल होने के बाद फोन में बैकग्राउंड वायरस और संदिग्ध प्रक्रियाएं चलने लगीं',
            'कंप्यूटर में कीलॉगर मालवेयर आ गया जो मेरी टाइपिंग और लॉगिन डेटा रिकॉर्ड कर रहा है',
            'संक्रमित फाइल खोलने के बाद एंटीवायरस ने सिस्टम में खतरनाक ट्रोजन पकड़ा',
            'फर्जी बैंकिंग एपीके से मोबाइल में स्पाइवेयर इंस्टॉल होकर ओटीपी और कॉन्टैक्ट्स पढ़ रहा है',
        ],
    },
    'Identity Theft': {
        'te': [
            'నా అనుమతి లేకుండా నా ఆధార్ మరియు ప్యాన్ కార్డు పత్రాలతో వేరే వ్యక్తి లోన్ తీసుకున్నాడు',
            'నా పేరు మరియు ఫోటో ఉపయోగించి గుర్తుతెలియని వ్యక్తి నకిలీ ప్రొఫైల్ తయారు చేశాడు',
            'దొంగిలించబడిన నా వ్యక్తిగత గుర్తింపు వివరాలతో కొత్త సిమ్ కార్డు మరియు ఖాతా తెరిచారు',
            'నా ఐడీ ప్రూఫ్‌ల కాపీలతో ఒక అపరిచితుడు క్రెడిట్ కార్డు కోసం దరఖాస్తు చేసి మోసం చేశాడు',
            'నా వ్యక్తిగత పత్రాలను దుర్వినియోగం చేసి నా పేరు మీద అక్రమంగా రుణం తీసుకున్నారు',
            'నా గుర్తింపు పత్రాలు కాపీ చేసి నా పేరుతో నకిలీ బ్యాంక్ ఖాతా నమోదు చేశారు',
        ],
        'hi': [
            'मेरी अनुमति के बिना मेरे आधार और पैन पहचान दस्तावेजों का उपयोग करके लोन ले लिया गया',
            'मेरे नाम और फोटो का इस्तेमाल करके किसी अज्ञात व्यक्ति ने नकली प्रोफाइल बना लिया',
            'मेरी चोरी हुई व्यक्तिगत पहचान जानकारी से नया सिम कार्ड और खाता खोल लिया गया',
            'मेरे आईडी प्रूफ दस्तावेजों की कॉपी से किसी अनजान ने क्रेडिट कार्ड के लिए आवेदन किया',
            'मेरे पहचान दस्तावेजों का दुरुपयोग करके मेरे नाम पर फर्जी कर्ज लिया गया',
            'मेरी निजी पहचान विवरण के जरिए बिना सहमति के नकली खाता पंजीकृत किया गया',
        ],
    },
    'Account Takeover': {
        'te': [
            'ఎవరో నా సోషల్ మీడియా ఖాతా హ్యాక్ చేసి పాస్‌వర్డ్ మరియు రికవరీ ఈమెయిల్ మార్చేశారు',
            'అనధికార లాగిన్ జరిగి నా జీమెయిల్ ఖాతా లాక్ అయింది నేను యాక్సెస్ కోల్పోయాను',
            'నా ఇన్‌స్టాగ్రామ్ ఖాతా హైజాక్ చేసి టూ-ఫ్యాక్టర్ అథెంటికేషన్ ఆన్ చేసి నన్ను లాక్ అవుట్ చేశారు',
            'చొరబాటుదారుడు నా ఖాతా రికవరీ సెట్టింగ్స్ మార్చి నా అనుమతి లేకుండా మెసేజ్‌లు పంపుతున్నాడు',
            'నా వాట్సాప్ ఖాతా హ్యాక్ చేసి నా కాంటాక్టులకు డబ్బు అడుగుతూ సందేశాలు పంపుతున్నారు',
            'నా ఖాతాలోకి వేరే డివైస్ నుండి లాగిన్ అయి పాస్‌వర్డ్ మార్చి కంట్రోల్ తీసుకున్నారు',
        ],
        'hi': [
            'किसी ने मेरा सोशल मीडिया अकाउंट हैक करके पासवर्ड और रिकवरी ईमेल बदल दिया',
            'अनधिकृत लॉगिन के बाद मेरा ईमेल अकाउंट लॉक हो गया और मैं एक्सेस खो बैठा',
            'मेरा इंस्टाग्राम अकाउंट हाईजैक करके टू-फैक्टर सेटिंग बदल दी और मुझे लॉक आउट कर दिया',
            'हमलावर ने मेरी अकाउंट रिकवरी सेटिंग्स बदलकर मेरी अनुमति के बिना संदेश भेजने शुरू किए',
            'मेरा व्हाट्सएप अकाउंट हैक करके मेरे कॉन्टैक्ट्स से पैसे मांगे जा रहे हैं',
            'अज्ञात डिवाइस से मेरे खाते में लॉगिन करके प्रमाणीकरण विवरण बदल दिए गए',
        ],
    },
    'UPI Fraud': {
        'te': [
            'నకిలీ కొనుగోలుదారు క్యూఆర్ కోడ్ పంపి స్కాన్ చేయమనడంతో నా యూపీఐ ఖాతా నుండి డబ్బు కట్ అయింది',
            'యూపీఐ కలెక్ట్ రిక్వెస్ట్ ఆమోదిస్తే రిఫండ్ వస్తుందని నమ్మించి నా బ్యాంక్ బ్యాలెన్స్ డెబిట్ చేశారు',
            'ఫోన్‌పే లేదా గూగుల్ పే లో నకిలీ పేమెంట్ రిక్వెస్ట్ పంపి నా యూపీఐ పిన్ ఎంటర్ చేయించి డబ్బు దోచారు',
            'పేటీఎం క్యాష్‌బ్యాక్ వస్తుందని యూపీఐ లింక్ పంపి నా ఖాతా నుండి అనధికారికంగా డబ్బు కట్ చేశారు',
            'ఆటోపే యూపీఐ మ్యాండేట్ అప్రూవ్ చేయించి నా ఖాతా నుండి డబ్బు బదిలీ చేయించారు',
            'డబ్బు పంపే బదులు యూపీఐ కలెక్ట్ రిక్వెస్ట్ పంపి మోసపూరితంగా నా ఖాతా డెబిట్ చేశారు',
        ],
        'hi': [
            'नकली खरीदार ने क्यूआर कोड स्कैन करने को कहा और मेरे यूपीआई खाते से पैसे कट गए',
            'यूपीआई कलेक्ट रिक्वेस्ट को रिफंड बताकर अप्रूव करवाया और बैंक बैलेंस डेबिट हो गया',
            'फोनपे और गूगल पे पर फर्जी पेमेंट रिक्वेस्ट भेजकर यूपीआई पिन डलवाकर पैसे निकाल लिए',
            'पेटीएम कैशबैक के नाम पर यूपीआई लिंक भेजकर खाते से अनधिकृत कटौती की गई',
            'फर्जी ऑटोपे यूपीआई मैंडेट मंजूर करवाकर मेरे खाते से रकम ट्रांसफर कर ली गई',
            'पैसे मिलने के झांसे में यूपीआई कलेक्ट अनुरोध स्वीकार करने से मेरा नुकसान हुआ',
        ],
    },
    'Investment Fraud': {
        'te': [
            'నకిలీ ట్రేడింగ్ యాప్ అధిక లాభాలు వస్తాయని హామీ ఇచ్చి డిపాజిట్ తీసుకుని విత్‌డ్రా నిలిపివేసింది',
            'టెలిగ్రామ్ క్రిప్టో ఇన్వెస్ట్‌మెంట్ గ్రూప్ నకిలీ లాభాలు చూపించి విత్‌డ్రా చేయకుండా మోసం చేసింది',
            'స్టాక్ మార్కెట్ సలహాదారు అని నమ్మించి నకిలీ బ్రోకరేజ్ వెబ్‌సైట్‌లో పెట్టుబడి పెట్టించి పారిపోయారు',
            'ఫారెక్స్ ట్రేడింగ్ యాప్ లో లాభాలు రిలీజ్ చేయడానికి టాక్స్ ఫీజు కట్టాలని అడిగారు',
            'నిశ్చిత రాబడి వస్తుందని బోగస్ పెట్టుబడి పథకంలో డబ్బు వేయించి తిరిగి ఇవ్వలేదు',
            'క్రిప్టో మైనింగ్ ప్లాట్‌ఫారమ్ నకిలీ బ్యాలెన్స్ చూపించి విత్‌డ్రా రిక్వెస్ట్‌లను బ్లాక్ చేసింది',
        ],
        'hi': [
            'नकली ट्रेडिंग प्लेटफॉर्म ने गारंटीड रिटर्न का वादा करके पैसे जमा करवाए और निकासी रोक दी',
            'टेलीग्राम क्रिप्टो निवेश ग्रुप ने फर्जी मुनाफा दिखाकर विड्रॉल ब्लॉक कर दिया',
            'फर्जी स्टॉक ब्रोकरेज ऐप ने काल्पनिक लाभ दिखाया और पैसे निकालने पर टैक्स फीस मांगी',
            'फॉरेक्स ट्रेडिंग स्कीम में निवेश सलाहकार बनकर पैसे लगवाए और बाद में संपर्क बंद कर दिया',
            'पोंजी निवेश योजना में दोगुने मुनाफे का लालच देकर जमा राशि हड़प ली गई',
            'नकली क्रिप्टो एक्सचेंज ने डैशबोर्ड पर लाभ दिखाया लेकिन विड्रॉल रिक्वेस्ट अस्वीकार कर दी',
        ],
    },
    'Job Fraud': {
        'te': [
            'నకిలీ రిక్రూటర్ వర్క్ ఫ్రమ్ హోమ్ ఉద్యోగం ఇస్తామని రిజిస్ట్రేషన్ ఫీజు తీసుకుని బ్లాక్ చేశాడు',
            'ఉద్యోగ ఆఫర్ లెటర్ పంపి ట్రైనింగ్ మరియు సెక్యూరిటీ డిపాజిట్ కట్టాలని మోసం చేశారు',
            'టెలిగ్రామ్ పార్ట్‌టైమ్ టాస్క్ ఉద్యోగం పేరుతో ప్రీపెయిడ్ డిపాజిట్లు వసూలు చేసి డబ్బు తిరిగి ఇవ్వలేదు',
            'ఇంటర్వ్యూ ఫీజు మరియు డాక్యుమెంట్ వెరిఫికేషన్ పేరుతో నకిలీ కంపెనీ డబ్బు వసూలు చేసింది',
            'విదేశీ ఉద్యోగం ఇప్పిస్తామని కన్సల్టెంట్ వీసా ప్రాసెసింగ్ ఫీజు తీసుకుని కనిపించకుండా పోయాడు',
            'హెచ్ఆర్ మేనేజర్ అని నటిస్తూ ల్యాప్‌టాప్ డిపాజిట్ కట్టాలని ఉద్యోగ మోసం చేశారు',
        ],
        'hi': [
            'नकली रिक्रूटर ने वर्क फ्रॉम होम नौकरी के नाम पर रजिस्ट्रेशन फीस ली और ब्लॉक कर दिया',
            'फर्जी जॉब ऑफर लेटर भेजकर ट्रेनिंग और सिक्योरिटी डिपॉजिट के पैसे ठग लिए',
            'टेलीग्राम पार्ट-टाइम टास्क जॉब स्कीम में प्रीपेड डिपॉजिट लेकर कमीशन और पैसे रोक लिए',
            'इंटरव्यू और सत्यापन शुल्क के नाम पर फर्जी भर्ती एजेंट ने पैसे लेकर संपर्क तोड़ दिया',
            'विदेश में नौकरी का झांसा देकर वीजा और प्रोसेसिंग फीस के रूप में रकम हड़प ली',
            'एचआर मैनेजर बनकर लैपटॉप सुरक्षा शुल्क की मांग कर रोजगार धोखाधड़ी की गई',
        ],
    },
    'Online Shopping Fraud': {
        'te': [
            'ఆన్‌లైన్ సెల్లర్ ఫోన్ కోసం అడ్వాన్స్ పేమెంట్ తీసుకుని ప్రొడక్ట్ డెలివరీ చేయలేదు',
            'నకిలీ షాపింగ్ వెబ్‌సైట్ డబ్బు వసూలు చేసి నకిలీ ట్రాకింగ్ నంబర్ ఇచ్చి వస్తువు పంపలేదు',
            'ఇన్‌స్టాగ్రామ్ స్టోర్‌లో ఆర్డర్ చేసి డబ్బు కట్టిన తర్వాత వ్యాపారి నా నంబర్ బ్లాక్ చేశాడు',
            'ఓఎల్‌ఎక్స్ వ్యాపారి ల్యాప్‌టాప్ డెలివరీ ఛార్జీలు తీసుకుని కనిపించకుండా పోయాడు',
            'తక్కువ ధరకు వస్తువులు ఇస్తామని ఆన్‌లైన్ స్టోర్ పూర్తి చెల్లింపు తీసుకుని ఖాళీ బాక్స్ పంపింది',
            'ఈ-కామర్స్ లిస్టింగ్ లో చెల్లింపు చేసిన తర్వాత మర్చంట్ వస్తువు షిప్ చేయకుండా మోసం చేశాడు',
        ],
        'hi': [
            'ऑनलाइन विक्रेता ने फोन के लिए एडवांस पेमेंट ले लिया लेकिन उत्पाद डिलीवर नहीं किया',
            'नकली शॉपिंग वेबसाइट ने पैसे लेकर फर्जी ट्रैकिंग नंबर दिया और सामान नहीं भेजा',
            'इंस्टाग्राम स्टोर पर ऑर्डर का भुगतान करने के बाद व्यापारी ने मेरा नंबर ब्लॉक कर दिया',
            'क्लासिफाइड मार्केटप्लेस विक्रेता ने एडवांस डिलीवरी शुल्क लेकर संपर्क बंद कर दिया',
            'ऑनलाइन दुकान ने डिस्काउंट सामान के पैसे लिए और खाली डिब्बा भेजकर रिफंड नहीं दिया',
            'ई-कॉमर्स पोर्टल पर प्रीपेड भुगतान के बाद मर्चेंट ने ऑर्डर शिप नहीं किया',
        ],
    },
    'Sextortion': {
        'te': [
            'అపరిచితుడు వీడియో కాల్ రికార్డ్ చేసి డబ్బు ఇవ్వకపోతే ప్రైవేట్ వీడియో బయటపెడతానని బ్లాక్‌మెయిల్ చేస్తున్నాడు',
            'నా ఫోటోలను మార్ఫ్ చేసి నగ్న చిత్రాలు పోస్ట్ చేస్తానని బెదిరించి డబ్బు డిమాండ్ చేస్తున్నారు',
            'వ్యక్తిగత అంతరంగిక చిత్రాలను నా కాంటాక్టులకు పంపుతానని ఆన్‌లైన్‌లో ఎక్స్‌టార్షన్ చేస్తున్నారు',
            'వాట్సాప్‌లో ప్రైవేట్ స్క్రీన్‌షాట్లు చూపించి డబ్బు చెల్లించకపోతే పరువు తీస్తానని బెదిరించారు',
            'డేటింగ్ యాప్‌లో పరిచయమైన వ్యక్తి అసభ్యకర వీడియో రికార్డ్ చేసి డబ్బు కోసం బ్లాక్‌మెయిల్ చేస్తున్నాడు',
            'వెబ్‌క్యామ్ హ్యాక్ చేశానని నకిలీ ఈమెయిల్ పంపి ప్రైవేట్ వీడియో లీక్ చేస్తానని బెదిరించారు',
        ],
        'hi': [
            'अज्ञात व्यक्ति ने वीडियो कॉल रिकॉर्ड करके पैसे न देने पर निजी वीडियो वायरल करने की धमकी दी',
            'मेरी तस्वीरों को मॉर्फ करके अश्लील फोटो पोस्ट करने की धमकी देकर ब्लैकमेल किया जा रहा है',
            'निजी अंतरंग तस्वीरें मेरे परिवार और कॉन्टैक्ट्स को भेजने की धमकी देकर पैसे मांगे गए',
            'व्हाट्सएप पर प्राइवेट स्क्रीनशॉट भेजकर बदनाम करने की धमकी और फिरौती की मांग की गई',
            'डेटिंग ऐप पर मिले व्यक्ति ने वीडियो रिकॉर्ड करके डिलीट करने के बदले पैसे वसूले',
            'वेबकैम हैक करने का दावा कर निजी वीडियो लीक न करने के लिए ब्लैकमेल किया गया',
        ],
    },
}

CONTEXT_SENTENCES_MULTI = {
    'en': [
        'I noticed this yesterday.',
        'I reported the incident to support.',
        'I saved the relevant messages and screenshots.',
        'I am requesting an investigation.',
        'This happened during the evening.',
        'I have retained call logs and transaction records.',
        'I realized it was a scam shortly afterward.',
        'I did not authorize or consent to this activity.',
        'I have stopped all communication with the person.',
        'I am submitting all available evidence for review.',
    ],
    'te': [
        'నేను దీన్ని నిన్న గమనించాను.',
        'సంబంధిత మెసేజ్‌లు మరియు స్క్రీన్‌షాట్‌లను సేవ్ చేశాను.',
        'దయచేసి దీనిపై విచారణ జరపాలని కోరుతున్నాను.',
        'నేను ఈ లావాదేవీకి అనుమతి ఇవ్వలేదు.',
        'కాల్ లాగ్‌లు మరియు రసీదులు నా దగ్గర ఉన్నాయి.',
    ],
    'hi': [
        'मैंने यह घटना कल देखी।',
        'मैंने सभी संदेश और स्क्रीनशॉट सुरक्षित रखे हैं।',
        'कृपया इस मामले की जांच करने का अनुरोध है।',
        'मैंने इस गतिविधि के लिए कोई अनुमति नहीं दी थी।',
        'मेरे पास कॉल लॉग और लेनदेन के रिकॉर्ड मौजूद हैं।',
    ],
}


def generate():
    rng = random.Random(42)
    rows = []
    for label, families in SCENARIOS.items():
        for i, scenario in enumerate(families):
            split = 'train' if i < 14 else 'validation' if i < 18 else 'test'
            n_variants = 18 if split == 'train' else 10
            for j in range(n_variants):
                c1, c2 = rng.sample(CONTEXT_SENTENCES_MULTI['en'], 2)
                variant_style = j % 3
                if variant_style == 0:
                    text = f'{scenario}. {c1} {c2}'
                elif variant_style == 1:
                    text = f'{scenario}. {c1}'
                else:
                    text = f'{c1} {scenario}. {c2}'
                rows.append(dict(text=text, label=label, split=split, family=f'{label}-en-{i}'))

        for lang_code, lang_families in MULTILINGUAL_SCENARIOS.get(label, {}).items():
            for i, scenario in enumerate(lang_families):
                split = 'train' if i < 4 else 'validation' if i == 4 else 'test'
                n_variants = 12 if split == 'train' else 6
                for j in range(n_variants):
                    c1, c2 = rng.sample(CONTEXT_SENTENCES_MULTI[lang_code], 2)
                    text = f'{scenario}. {c1} {c2}' if j % 2 == 0 else f'{c1} {scenario}.'
                    rows.append(dict(text=text, label=label, split=split, family=f'{label}-{lang_code}-{i}'))
    return pd.DataFrame(rows)


def build_pipeline(c_value: float):
    token_pat = r'(?u)[\w\u0900-\u097F\u0C00-\u0C7F]{2,}'
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=token_pat)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=3)),
    ])
    return Pipeline([
        ('features', features),
        ('clf', LogisticRegression(max_iter=2000, C=c_value, class_weight='balanced')),
    ])


def main():
    df = generate()
    df.to_csv(ROOT / 'dataset.csv', index=False)
    train_df = df[df.split == 'train']
    val_df = df[df.split == 'validation']

    best_c = 2.0
    best_key = (-1.0, -999.0)
    for c_val in [0.5, 1.0, 2.0, 4.0, 6.0]:
        candidate = build_pipeline(c_val)
        candidate.fit(train_df.text, train_df.label)
        probs = candidate.predict_proba(val_df.text)
        preds = candidate.classes_[probs.argmax(axis=1)]
        macro_f1 = f1_score(val_df.label, preds, average='macro')
        val_loss = log_loss(val_df.label, probs, labels=candidate.classes_)
        key = (round(macro_f1, 4), -val_loss)
        print(f'C={c_val}: val_macro_f1={macro_f1:.4f}, val_log_loss={val_loss:.4f}')
        if key > best_key:
            best_key = key
            best_c = c_val

    model = build_pipeline(best_c)
    model.fit(train_df.text, train_df.label)
    joblib.dump(model, ROOT / 'model.joblib')

    metrics = {'selected_C': best_c}
    for split in ['validation', 'test']:
        d = df[df.split == split]
        p = model.predict(d.text)
        metrics[split] = dict(
            report=classification_report(d.label, p, output_dict=True, zero_division=0),
            labels=list(model.classes_),
            confusion_matrix=confusion_matrix(d.label, p, labels=model.classes_).tolist(),
        )
    (ROOT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Selected C:', best_c)
    print('Accuracies:', {s: round(metrics[s]['report']['accuracy'], 4) for s in ['validation', 'test']})
    print('Macro F1:', {s: round(metrics[s]['report']['macro avg']['f1-score'], 4) for s in ['validation', 'test']})


if __name__ == '__main__':
    main()
