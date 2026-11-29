# Dataset recording protocol

For the person recording the sign dataset. Follow it exactly: a model is only as good as its data, and inconsistent recordings cannot be fixed later.

## What we are recording

Short video clips, each of **one sign** by **one person**, filmed from the wearer's own eye level (first-person view), with hands at **chest height**. The sign list is in the Recorder app (from `ml/configs/vocab_v1.csv`).

Every sign must be checked against the official **ISLRTC Indian Sign Language dictionary** (islrtc.nic.in) before recording. If our list and the dictionary differ, the dictionary wins: tell the software team so the list can be updated.

## Equipment

- An Android phone with the **VisionBeat Recorder** app (see SETUP.md for installing it).
- A head strap or cap clip that holds the phone **at the temple, rear camera facing forward**, like glasses. Never use the selfie camera.
- The phone in **landscape**, tilted slightly down so the chest area is in view. The green box on screen shows where the hands should be.

## Who to record

- **At least 10-20 different signers**, more is better. Different ages, genders, skin tones, hand sizes, and both right- and left-handed people.
- Real ISL users (deaf signers, ISL teachers, interpreters), not people copying from videos.
- Every signer signs the **consent form** (CONSENT_FORM.md) first. Write the form number in the app.
- Use **signer IDs** like `S001`, `S002`, never names. Keep the list of names and IDs on paper, locked away, separate from the videos.
- Children (under 18) only with a parent or guardian's signed consent.

## How to record

1. Open the Recorder, enter the signer ID and consent number, tick the consent box, pick the lighting and dominant hand.
2. For each sign: tap **Record**, wait for 3-2-1, then perform the sign once, naturally, within the 3 seconds. Start with hands resting low, sign, return hands to rest.
3. Record **15 clips per sign per signer** (the counter turns green at 15). Vary slightly between takes: a bit faster, slower, closer, further.
4. Record **15-20 background clips** per signer (the "Background clip" button): hands resting, scratching, adjusting hair or glasses, pointing at something, holding a cup or phone, waving to someone. These teach the model what is *not* a sign.
5. If a take goes wrong, just record it again and note the time; bad clips can be removed later.

## Variety (important)

Across all sessions, cover:
- **Places:** indoors (home, office, shop), outdoors (shade and sunlight).
- **Light:** bright, normal, dim evening light.
- **Clothing:** short and long sleeves, different colours, bangles, watches, rings.
- **Backgrounds:** plain walls, busy rooms, people walking behind.

Do not record everything in one room with the same light.

## Uploading

At the end of each day: in the Recorder, tap **Export all clips (zip)** and upload the zip to the shared Google Drive folder. Do not delete clips from the phone until the software team confirms they arrived.

## Night / IR data (after the prototype arrives)

The glasses' IR camera needs its own dataset. Once the prototype arrives, record the same signs with the glasses themselves in dim light and complete darkness (`dark_ir` lighting), with the same signers where possible.

## Quality checklist (each session)

- [ ] Consent form signed, number entered
- [ ] Phone at the temple, rear camera, landscape, chest area in view
- [ ] Both hands stay inside the frame for the whole sign
- [ ] 15 clips per sign, 15-20 background clips
- [ ] Lighting set correctly in the app
- [ ] Zip uploaded to Drive
