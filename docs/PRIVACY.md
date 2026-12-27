# Privacy guide

This page describes what the software does and what is left to you. It is not legal advice.

A license plate can be linked to a person, so KVKK (Law No. 6698) and GDPR treat it as personal data.
Whoever runs PlateLens on footage of other people's vehicles is responsible for that processing.

## What PlateLens does

- **Stores nothing in the API.** Photos are processed in memory, and responses carry
  `Cache-Control: no-store`. Plate text is not logged.
- **Runs locally.** After the models are downloaded, no data leaves the machine.
- **Anonymises irreversibly.** Each plate is reduced to 12 colour blocks before smoothing. Copies
  carry no EXIF data, so location is removed too.
- **Looks harder when hiding.** Anonymising searches at two sizes with a low threshold. Even so, it missed
  73 of 902 plates in an [independent test](MODEL_CARD.md#results-on-independent-photos), so check
  the results before publishing them.

## What is up to you

1. Have a legal basis, and tell people about the recording, for example with a sign.
2. Prefer `platelens anonymize` when you do not need the text.
3. If you only count vehicles, store pseudonyms and keep the key somewhere else:

   ```python
   from platelens import pseudonym

   vehicle_id = pseudonym(plate.text, key)  # key: at least 16 random bytes
   ```

   Pseudonyms are still personal data while the key exists. Changing the key regularly limits how
   long a vehicle can be followed.
4. Delete plate text as soon as its purpose is fulfilled.
5. Have a person confirm any reading that affects someone.
