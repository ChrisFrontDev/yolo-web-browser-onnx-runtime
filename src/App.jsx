import "./assets/App.css";
import { useEffect, useRef, useState, useCallback } from "react";
import { model_loader } from "./utils/model_loader";
import { inference_pipeline } from "./utils/inference_pipeline";
import { draw_bounding_boxes } from "./utils/draw_bounding_boxes";
import classes from "./utils/yolo_classes.json";

// config
const input_shape = [1, 3, 192, 192];
const topk = 20;
const iou_threshold = 0.45;
const score_threshold = 0.6;

function App() {
  // setting Refs
  const deviceRef = useRef(null);
  const modelRef = useRef(null);
  const [customModels, setCustomModels] = useState([]);
  const [cameras, setCameras] = useState([]);
  const cameraSelectorRef = useRef(null);
  const [camera_stream, setCameraStream] = useState(null);
  const [sessionsConfig, setSessionsConfig] = useState(null);

  // content Refs
  const imgRef = useRef(null);
  const [imgSrc, setImgSrc] = useState(null);
  const overlayRef = useRef(null);
  const cameraRef = useRef(null);
  const inputCanvasRef = useRef(null);

  // model status Ref
  const [warnUpTime, setWarnUpTime] = useState(0);
  const [inferenceTime, setInferenceTime] = useState(0);
  const modelStatusRef = useRef(null);
  const [details, setDetails] = useState([]);

  // button Refs
  const openImageRef = useRef(null);
  const [isModelLoaded, setIsModelLoaded] = useState(false);

  // Add this at the top with other refs
  const inferenceRunning = useRef(false);
  const lastResults = useRef(null);

  useEffect(() => {
    loadModel();
    getCameras();
  }, []);

  // Helper to dynamically import ONNX Runtime submodule
  const importOrt = async (device) => {
    if (device === "webgpu") {
      return await import("onnxruntime-web/webgpu");
    } else if (device === "webgl") {
      return await import("onnxruntime-web/webgl");
    } else {
      return await import("onnxruntime-web");
    }
  };

  const loadModel = useCallback(async () => {
    const modelStatusEl = modelStatusRef.current;
    modelStatusEl.textContent = "Loading model...";
    modelStatusEl.style.color = "red";
    setIsModelLoaded(false);

    let device = deviceRef.current.value;
    const selectedModel = modelRef.current.value;
    const customModel = customModels.find(
      (model) => model.url === selectedModel
    );

    const model_path = customModel
      ? customModel.url
      : `${window.location.href}/models/${selectedModel}.onnx`;
    const nms_path = `${window.location.href}/yolo-decoder.onnx`;

    // Helper to try loading a model with a given device/backend
    const tryLoad = async (deviceToTry) => {
      console.log(`[ORT] Attempting to load model with backend: ${deviceToTry}`);
      console.log(`[ORT] Model path:`, model_path);
      console.log(`[ORT] NMS path:`, nms_path);
      // Dynamically import ort
      const importedOrt = await importOrt(deviceToTry);
      // Prepare config tensors using importedOrt
      const configWithOrt = {
        input_shape: input_shape,
        tensor_topk: new importedOrt.Tensor("int32", new Int32Array([topk])),
        tensor_iou_threshold: new importedOrt.Tensor(
          "float32",
          new Float32Array([iou_threshold])
        ),
        tensor_score_threshold: new importedOrt.Tensor(
          "float32",
          new Float32Array([score_threshold])
        ),
      };
      const start = performance.now();
      const { yolo_model, nms } = await model_loader(
        importedOrt,
        deviceToTry,
        model_path,
        nms_path,
        configWithOrt
      );
      const end = performance.now();
      setSessionsConfig({
        yolo_model: yolo_model,
        nms: nms,
        input_shape: input_shape,
        tensor_topk: configWithOrt.tensor_topk,
        tensor_iou_threshold: configWithOrt.tensor_iou_threshold,
        tensor_score_threshold: configWithOrt.tensor_score_threshold,
        ort: importedOrt,
      });
      setWarnUpTime((end - start).toFixed(2));
      setIsModelLoaded(true);
      console.log(`[ORT] Model loaded successfully with backend: ${deviceToTry} (warmup: ${(end - start).toFixed(2)}ms)`);
    };

    try {
      await tryLoad(device);
      modelStatusEl.textContent = "Model loaded";
      modelStatusEl.style.color = "green";
    } catch (error) {
      // Check for WASM SIMD or backend errors
      const errorMsg = error?.toString() || "";
      const isSIMDOrBackendError =
        errorMsg.includes("no available backend found") ||
        errorMsg.includes("WebAssembly SIMD is not supported") ||
        errorMsg.includes("no backend");

      console.error(`[ORT] Model loading failed with backend: ${device}`, error);

      // Fallback logic: try the other backend if possible
      let fallbackDevice = null;
      if (isSIMDOrBackendError) {
        if (device === "wasm") fallbackDevice = "webgl";
        else if (device === "webgl") fallbackDevice = "wasm";
      }

      if (fallbackDevice) {
        console.log(`[ORT] Attempting fallback to backend: ${fallbackDevice}`);
        try {
          await tryLoad(fallbackDevice);
          modelStatusEl.textContent = `Model loaded (fallback to ${fallbackDevice})`;
          modelStatusEl.style.color = "orange";
          console.log(`[ORT] Model loaded successfully with fallback backend: ${fallbackDevice}`);
          return;
        } catch (fallbackError) {
          // If fallback also fails, show user-friendly message
          modelStatusEl.textContent =
            "Model loading failed: Your device or browser does not support the required features for ONNX Runtime Web. Please try a newer device or browser.";
          modelStatusEl.style.color = "red";
          console.error(`[ORT] Fallback backend (${fallbackDevice}) also failed.`, fallbackError);
          console.error("Primary and fallback backend failed:", error, fallbackError);
          setIsModelLoaded(false);
          return;
        }
      }

      // If not a backend error, show the original error
      modelStatusEl.textContent = "Model loading failed";
      modelStatusEl.style.color = "red";
      setIsModelLoaded(false);
      console.error(`[ORT] Model loading failed with unknown error:`, error);
    }
  }, [customModels]);

  // handles
  const handle_AddModel = useCallback((event) => {
    const file = event.target.files[0];
    if (file) {
      const fileName = file.name.replace(".onnx", "");
      setCustomModels((prevModels) => [
        ...prevModels,
        { name: fileName, url: URL.createObjectURL(file) },
      ]);
    }
  }, []);

  const handle_OpenImage = useCallback((event) => {
    const file = event.target.files[0];
    if (file) {
      setImgSrc(URL.createObjectURL(file));
      openImageRef.current.disabled = true;
      event.target.value = null;
    }
  }, []);

  const handle_ImageLoad = useCallback(async () => {
    overlayRef.current.width = imgRef.current.width;
    overlayRef.current.height = imgRef.current.height;
    if (!sessionsConfig || !sessionsConfig.ort) return;
    const [results, results_inferenceTime] = await inference_pipeline(
      sessionsConfig.ort,
      imgRef.current,
      sessionsConfig
    );
    setDetails(results);
    setInferenceTime(results_inferenceTime);
    draw_bounding_boxes(results, overlayRef.current);
  }, [sessionsConfig]);

  const getCameras = useCallback(async () => {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter(
      (device) => device.kind === "videoinput"
    );
    setCameras(videoDevices);
  }, []);

  const handle_ToggleCamera = useCallback(async () => {
    if (camera_stream) {
      // stop camera
      camera_stream.getTracks().forEach((track) => track.stop());
      cameraRef.current.srcObject = null;
      setCameraStream(null);
      overlayRef.current.width = 0;
      overlayRef.current.height = 0;
    } else {
      // start camera with optimized settings for CPU
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: cameraSelectorRef.current.value,
          width: { ideal: 320, max: 640 },
          height: { ideal: 240, max: 480 },
          frameRate: { ideal: 8, max: 12 },
          facingMode: "environment"
        },
        audio: false,
      });
      setCameraStream(stream);
      cameraRef.current.srcObject = stream;
    }
  }, [camera_stream]);

  const handle_cameraLoad = useCallback(() => {
    const inputCanvasCtx = inputCanvasRef.current.getContext("2d", {
      willReadFrequently: true,
      alpha: false
    });
    
    const processWidth = 320;
    const processHeight = 240;
    
    inputCanvasCtx.canvas.width = processWidth;
    inputCanvasCtx.canvas.height = processHeight;
    overlayRef.current.width = processWidth;
    overlayRef.current.height = processHeight;
    
    inputCanvasCtx.imageSmoothingEnabled = false;
    
    handle_frame_continuous(inputCanvasCtx);
  }, [sessionsConfig]);

  const handle_frame_continuous = useCallback(
    async (ctx) => {
      if (!cameraRef.current.srcObject) {
        return;
      }

      if (inferenceRunning.current) {
        setTimeout(() => handle_frame_continuous(ctx), 200);
        return;
      }

      inferenceRunning.current = true;

      try {
        ctx.drawImage(
          cameraRef.current,
          0,
          0,
          ctx.canvas.width,
          ctx.canvas.height
        );

        if (!sessionsConfig || !sessionsConfig.ort) return;
        const [results, results_inferenceTime] = await inference_pipeline(
          sessionsConfig.ort,
          inputCanvasRef.current,
          sessionsConfig
        );

        if (
          results.length > 0 ||
          !lastResults.current ||
          Math.abs(parseFloat(results_inferenceTime) - parseFloat(inferenceTime)) > 200
        ) {
          setDetails(results);
          setInferenceTime(results_inferenceTime);
          draw_bounding_boxes(results, overlayRef.current);
          lastResults.current = results;
        }
      } catch (error) {
        console.error("Inference error:", error);
      } finally {
        inferenceRunning.current = false;
      }

      setTimeout(() => handle_frame_continuous(ctx), 250);
    },
    [sessionsConfig, inferenceTime]
  );

  return (
    <>
     <div id="btn-container" className=" flex justify-around z-50 absolute top-0 left-0 w-full">
        <button
          className="btn"
          disabled={camera_stream || !isModelLoaded}
          onClick={() => {
            if (!imgSrc) {
              openImageRef.current.click();
            } else {
              setImgSrc("");
              openImageRef.current.disabled = false;
              overlayRef.current.width = 0;
              overlayRef.current.height = 0;
            }
          }}
        >
          {imgSrc ? "Close Image" : "Open Image"}
          <input
            type="file"
            accept="image/*"
            hidden
            ref={openImageRef}
            onChange={handle_OpenImage}
          />
        </button>

        <button
          className="btn"
          onClick={handle_ToggleCamera}
          disabled={cameras.length === 0 || imgSrc || !isModelLoaded}
        >
          {camera_stream ? "Close Camera" : "Open Camera"}
        </button>

        <label className="btn cursor-pointer">
          <input
            type="file"
            accept=".onnx"
            onChange={handle_AddModel}
            // ref={modelFileInputRef}
            hidden
          />
          <span>Add model</span>
        </label>
      </div>
      <h1 className="my-8 text-4xl">Yolo Object Detection</h1>

      <div
        id="setting-container"
        className=" flex flex-wrap justify-center items-center gap-2 w-full"
      >
        <div id="device-selector-container">
          <label htmlFor="device-selector">Backend:</label>
          <select name="device-selector" ref={deviceRef} onChange={loadModel}>
            <option value="wasm">Wasm(cpu)</option>
            <option value="webgpu">webGPU</option>
            <option value="webgl">WebGL</option>
          </select>
        </div>
        <div id="model-selector-container">
          <label htmlFor="model-selector">Model:</label>
          <select name="model-selector" ref={modelRef} onChange={loadModel}>
            <option value="classify-model-roboflow-v2">classify-model-roboflow-v2</option>
            {/* <option value="yolo11n-simplify-dynamic">yolo11n-2.6M</option>
            <option value="yolo11s-simplify-dynamic">yolo11s-9.4M</option>
            <option value="yolo11m-simplify-dynamic">yolo11m-20.1M</option> */}
            {customModels.map((model, index) => (
              <option key={index} value={model.url}>
                {model.name}
              </option>
            ))}
          </select>
        </div>
        <div id="camera-selector-container">
          <label htmlFor="camera-selector">Select Camera:</label>
          <select ref={cameraSelectorRef}>
            {cameras.map((camera, index) => (
              <option key={index} value={camera.deviceId}>
                {camera.label || `Camera ${index + 1}`}
              </option>
            ))}
          </select>
        </div>
      </div>

     


      <div className="bg-stone-700 shadow-lg relative flex justify-center items-center w-full max-w-full min-h-[300px]">
        <canvas ref={inputCanvasRef} hidden></canvas>
        <video
          className='absolute inset-0 size-full object-contain'
          ref={cameraRef}
          onLoadedData={handle_cameraLoad}
          hidden={!camera_stream}
          autoPlay
          playsInline
          muted
        ></video>
        <img
          id="img"
          ref={imgRef}
          src={imgSrc}
          onLoad={handle_ImageLoad}
          className="block inset-0 max-w-[480px] max-h-[360px] rounded-lg"
        />
        <canvas ref={overlayRef} className="absolute"></canvas>
      </div>

    
      <div id="model-status-container" className="text-xl">
        <div
          id="inferenct-time-container"
          className="flex justify-evenly text-base my-4"
        >
          <p>
            Warm up: <span className="text-lime-500">{warnUpTime}ms</span>
          </p>
          <p>
            Inference: <span className="text-lime-500">{inferenceTime}ms</span>
          </p>
        </div>
        <p
          className={isModelLoaded ? "" : "animate-pulse"}
          ref={modelStatusRef}
        >
          Model not loaded
        </p>
      </div>

      <details className="text-gray-200 group" open={false}>
        <summary className="my-4 hover:text-gray-400 cursor-pointer transition-colors duration-200">
          Detected objects
        </summary>
        <div
          className="transition-all duration-200 ease-in-out transform origin-top
                  group-open:animate-details-show"
        >
          <table
            className="text-left w-full mx-auto border-collapse table-auto text-sm 
                bg-gray-800 rounded-md overflow-hidden"
          >
            <thead className="bg-gray-700">
              <tr>
                <th className="border-b border-gray-600 p-4 text-gray-100">
                  Number
                </th>
                <th className="border-b border-gray-600 p-4 text-gray-100">
                  ClassName
                </th>
                <th className="border-b border-gray-600 p-4 text-gray-100">
                  Confidence
                </th>
              </tr>
            </thead>
            <tbody>
              {details.map((item, index) => (
                <tr
                  key={index}
                  className="hover:bg-gray-700 transition-colors text-gray-300"
                >
                  <td className="border-b border-gray-600 p-4">{index + 1}</td>
                  <td className="border-b border-gray-600 p-4">
                    {classes.class[item.class_idx]}
                  </td>
                  <td className="border-b border-gray-600 p-4">
                    {(item.score * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}

export default App;
