# VoiceIT

**Real-time sign language captions and optional speech for Google Meet**

VoiceIT is a Chrome extension in development for people who use Indian Sign Language (ISL). The goal is to let a signer participate in a Google Meet conversation while other participants read English captions or hear optional synthesised speech. Only the signer should need to install VoiceIT.

> **Phase 0 · Feasibility testing**  
> The current prototype displays scripted captions. Sign recognition, speech output and the Chrome extension are planned. Live delivery through Google Meet still needs verification.

## The meeting experience

Imagine a colleague sharing a screen and moving through slides too quickly. A signer wants to ask them to slow down before they move on.

1. The signer follows the presenter using Google Meet’s built-in speech captions.
2. The signer signs a request. VoiceIT recognises the supported request locally and displays “Please slow down” on the outgoing video.
3. The presenter reads the request on the signer’s video tile. If the signer has enabled speech, the presenter also hears it.

This is the intended experience. The first recognition pilot will focus on five short, isolated requests and responses selected with fluent ISL users. Translating continuous conversation is a longer-term research goal.

## Try the caption simulation

Open [VoiceIT-overlay.html](./VoiceIT-overlay.html) locally in a browser. Four sample captions appear in sequence, each for four seconds, followed by a four-second pause. The cycle repeats automatically. The HTML file needs no camera access, model or API key.

### Test on a second device

The first experiment asks whether another participant can read a caption without installing anything or losing sight of the signer’s hands.

You’ll need a webcam, [OBS Studio](https://obsproject.com/), Chrome and a second device.

1. In OBS, create a 1280 × 720 scene and add your webcam as a **Video Capture Device**.
2. Add a **Browser** source above the webcam. Enable **Local file**, select `VoiceIT-overlay.html` and set the source to 1280 × 720.
3. Select **Start Virtual Camera**. In a private Google Meet call, choose **OBS Virtual Camera** as your camera and turn off visual effects.
4. Join from a second device with its microphone and speakers muted. Leave Meet captions off on that device so you can distinguish the overlay.
5. Check all four messages in the grid, with the signer pinned and during screen sharing. Watch for cropped text, hidden hands and captions that linger during the pause.
6. Switch Meet back to your physical camera and stop the virtual camera in OBS.

**Pass condition** — The receiver can read all four messages in both grid and pinned views. Captions clear during the pause, and the signer’s face and hands remain visible. Record presentation and mobile results separately in the [Phase 0 test plan](./VoiceIT-Phase-0.md).

## Proposed design

| Component | Responsibility |
| --- | --- |
| Chrome extension | Let the signer start, preview, pause and clear captions |
| Local processing service | Track hand, face and body movements across video frames |
| Recognition model | Match a supported intent, suppress uncertain predictions and avoid duplicates |
| Virtual camera | Combine the webcam feed and captions into a video source for Meet |
| Optional speech output | Read approved captions aloud with the signer’s permission |

The virtual camera approach places captions directly in the video. Viewers may miss them when the tile is hidden or small. They also cannot independently resize or select the text. These limitations make screen sharing and mobile viewing important parts of the first test.

## Privacy and accessibility

- The prototype uses scripted text and collects no meeting data.
- The planned recognition service will process video locally, with no VoiceIT storage of meeting footage or landmarks by default.
- Captions embedded in video are visible to recipients and may appear in meeting recordings.
- Recognition errors can change what someone appears to say. The pilot will test missed requests, incorrect captions and accidental triggers with signers whose examples were excluded from training.

## Roadmap

- [x] Draft product requirements and build a simulated caption overlay.
- [ ] Verify remote caption readability in Google Meet.
- [ ] Review the proposed workflow and vocabulary with fluent ISL users.
- [ ] Confirm dataset permissions and train a five-intent baseline.
- [ ] Measure recognition accuracy, false captions and end-to-end delay.
- [ ] Connect extension controls to local recognition and video output.
- [ ] Prototype optional speech and verify that other participants can hear it.

## License

No open-source license has been granted. Please contact the repository owner before reusing, modifying or distributing the code, including for commercial purposes.
