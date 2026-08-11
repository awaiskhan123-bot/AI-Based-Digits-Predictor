// ==========================================
// CONFIGURATION
// ==========================================

const API_URL = "http://127.0.0.1:5000/predict";


// ==========================================
// CANVAS SETUP
// ==========================================

const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");


// ==========================================
// CANVAS SETTINGS
// ==========================================

function setupCanvas() {

    ctx.fillStyle = "#050812";

    ctx.fillRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.strokeStyle = "#ffffff";

    ctx.lineWidth = 18;

    ctx.lineCap = "round";

    ctx.lineJoin = "round";
}

setupCanvas();


// ==========================================
// DRAWING STATE
// ==========================================

let isDrawing = false;


// ==========================================
// GET MOUSE / TOUCH POSITION
// ==========================================

function getPosition(event) {

    const rect = canvas.getBoundingClientRect();

    let clientX;
    let clientY;

    if (event.touches) {

        clientX = event.touches[0].clientX;
        clientY = event.touches[0].clientY;

    } else {

        clientX = event.clientX;
        clientY = event.clientY;
    }

    const scaleX =
        canvas.width / rect.width;

    const scaleY =
        canvas.height / rect.height;

    return {

        x:
            (clientX - rect.left) * scaleX,

        y:
            (clientY - rect.top) * scaleY
    };
}


// ==========================================
// START DRAWING
// ==========================================

function startDrawing(event) {

    event.preventDefault();

    isDrawing = true;

    const position = getPosition(event);

    ctx.beginPath();

    ctx.moveTo(
        position.x,
        position.y
    );
}


// ==========================================
// DRAW
// ==========================================

function draw(event) {

    if (!isDrawing) {
        return;
    }

    event.preventDefault();

    const position = getPosition(event);

    ctx.lineTo(
        position.x,
        position.y
    );

    ctx.stroke();
}


// ==========================================
// STOP DRAWING
// ==========================================

function stopDrawing(event) {

    event.preventDefault();

    isDrawing = false;

    ctx.closePath();
}


// ==========================================
// MOUSE EVENTS
// ==========================================

canvas.addEventListener("mousedown", startDrawing);
canvas.addEventListener("mousemove", draw);
canvas.addEventListener("mouseup", stopDrawing);
canvas.addEventListener("mouseleave", stopDrawing);


// ==========================================
// TOUCH EVENTS
// ==========================================

canvas.addEventListener("touchstart", startDrawing, { passive: false });
canvas.addEventListener("touchmove", draw, { passive: false });
canvas.addEventListener("touchend", stopDrawing, { passive: false });


// ==========================================
// CLEAR CANVAS
// ==========================================

const clearButton = document.getElementById("clearButton");

clearButton.addEventListener("click", clearCanvas);

function clearCanvas() {

    setupCanvas();

    document.getElementById("predictionResult").textContent = "—";

    document.getElementById("confidenceResult").textContent =
        "Draw a digit or letter to begin";

    document.getElementById("confidenceFill").style.width = "0%";

    document.getElementById("resultMessage").textContent =
        "Your prediction will appear here.";

    document.getElementById("digitResults").innerHTML = "";
}


// ==========================================
// PREDICT BUTTON
// ==========================================

const predictButton = document.getElementById("predictButton");

predictButton.addEventListener("click", predictCharacters);


// ==========================================
// PREDICT CHARACTER(S)
// ==========================================

async function predictCharacters() {

    predictButton.disabled = true;
    predictButton.textContent = "Analyzing...";

    try {

        // ----------------------------------
        // CONVERT CANVAS TO IMAGE
        // ----------------------------------

        const blob = await new Promise(resolve => {
            canvas.toBlob(resolve, "image/png");
        });


        // ----------------------------------
        // CREATE FORM DATA
        // ----------------------------------

        const formData = new FormData();
        formData.append("image", blob, "canvas.png");


        // ----------------------------------
        // SEND IMAGE TO FLASK
        // ----------------------------------

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });


        // ----------------------------------
        // READ RESPONSE
        // ----------------------------------

        const data = await response.json();

        console.log("Backend response:", data);


        // ----------------------------------
        // CHECK RESPONSE
        // ----------------------------------

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Prediction failed.");
        }


        // ----------------------------------
        // MAIN PREDICTION (e.g. "3A7")
        // ----------------------------------

        const prediction = data.prediction;
        const characters = data.characters;

        document.getElementById("predictionResult").textContent = prediction;


        // ----------------------------------
        // INDIVIDUAL CHARACTERS
        // ----------------------------------

        const digitResults = document.getElementById("digitResults");
        digitResults.innerHTML = "";

        characters.forEach((item) => {

            const div = document.createElement("div");
            div.className = "digit-result";

            if (item.type === "letter") {
                div.classList.add("is-letter");
            }

            div.innerHTML = `
                <span class="digit-result-number">${item.character}</span>
                <span class="digit-result-confidence">${item.confidence}%</span>
            `;

            digitResults.appendChild(div);
        });


        // ----------------------------------
        // AVERAGE CONFIDENCE
        // ----------------------------------

        const totalConfidence = characters.reduce(
            (sum, item) => sum + item.confidence,
            0
        );

        const averageConfidence = totalConfidence / characters.length;

        document.getElementById("confidenceResult").textContent =
            `Average Confidence: ${averageConfidence.toFixed(2)}%`;

        document.getElementById("confidenceFill").style.width =
            `${averageConfidence}%`;


        // ----------------------------------
        // RESULT MESSAGE
        // ----------------------------------

        document.getElementById("resultMessage").textContent =
            `CNN recognized "${prediction}".`;

        console.log("Final prediction:", prediction);
        console.log("Individual characters:", characters);

    } catch (error) {

        console.error("Prediction error:", error);

        document.getElementById("predictionResult").textContent = "⚠";
        document.getElementById("confidenceResult").textContent = "Prediction failed";
        document.getElementById("confidenceFill").style.width = "0%";
        document.getElementById("resultMessage").textContent =
            error.message || "Could not connect to the CNN server.";

    } finally {

        predictButton.disabled = false;
        predictButton.textContent = "Recognize";
    }
}


// ==========================================
// STARTUP
// ==========================================

console.log("DeepVision frontend initialized successfully.");