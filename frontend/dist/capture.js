class MicrophoneCapture extends AudioWorkletProcessor {
  process(inputs) {
    const mono = inputs[0][0];
    if (mono?.length) this.port.postMessage(mono);
    // Leave the output buffer silent while the input is captured.
    return true;
  }
}
registerProcessor("microphone-capture", MicrophoneCapture);
