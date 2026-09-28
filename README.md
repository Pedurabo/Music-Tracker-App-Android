# Music Tracker

Music Tracker is a Python-based audio recognition and music-licensing prototype built around acoustic fingerprinting, song detection, usage logging, royalty calculation, compliance tracking, and mobile-money payment integrations.

The repository currently contains backend and signal-processing code rather than a committed Android application source tree.

## What the Repository Implements

### Audio fingerprinting

The project uses `librosa`, NumPy, SciPy, and SHA-1 based fingerprint generation to:

- load and normalize audio
- generate spectrograms
- identify stable local frequency peaks
- pair peaks within a bounded time window
- generate reproducible acoustic hashes
- match query fingerprints using temporal alignment

### Song detection API

A Flask API exposes song-detection functionality and accepts uploaded audio for matching.

Detection responses can include:

- detected song
- confidence
- match level
- song identifier
- licensing/compliance status
- royalty information

### Firestore-backed usage tracking

The detection workflow integrates with Firestore for:

- song metadata
- business subscription status
- usage logs
- artist information
- royalty data
- licensing violations

### Royalty processing

The repository includes a royalty-processing engine that:

- reads unprocessed usage logs
- calculates artist earnings
- applies compliance-based payout rules
- updates artist balances
- marks usage logs as processed

### Licensing and compliance

Business subscription status is represented with compliance states used during detection and royalty processing.

The Flask application also includes logic for flagging high-volume unlicensed usage.

### Mobile-money integration

The codebase contains payment clients for:

- MTN MoMo
- Airtel Money

Credentials are read from environment variables rather than hard-coded production secrets.

## Main Files

```text
app.py
fingerprint.py
fingerprinting_system.py
matcher.py
firebase_fingerprinter.py
firebase_indexer.py
royalty_engine.py
mtn_momo.py
airtel_money.py
audio_recognition.py
requirements.txt
```

## Technology Stack

- Python
- Flask
- librosa
- NumPy
- SciPy
- Google Cloud Firestore
- Requests
- MTN MoMo API
- Airtel Money API

## Matching Approach

The matching pipeline compares acoustic hashes and groups matching fingerprints by song and time-offset alignment.

Confidence is derived from the strongest aligned group relative to the number of query hashes, producing match levels such as:

- Unknown
- Weak match
- Moderate match
- Strong match

## Running Locally

Create a Python environment and install the dependencies:

```bash
pip install -r requirements.txt
```

The application expects its external service credentials and Firebase configuration to be supplied separately.

Start the Flask service with:

```bash
python app.py
```

## Current Status

This repository should currently be considered a backend/audio-recognition prototype.

The next major improvements would be:

- add automated tests for fingerprint generation and matching
- formalize environment-variable documentation
- add representative non-copyrighted test audio fixtures
- harden payment and Firestore failure handling
- separate development/sandbox configuration from production configuration
- add a real Android client only when its source is ready to be committed

## Author

**Joshua Wabulo**

- GitHub: https://github.com/Pedurabo
- LinkedIn: https://www.linkedin.com/in/joshua-wabulo-025894275/
