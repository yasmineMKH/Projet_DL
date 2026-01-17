// function sendImage() {
//     const input = document.getElementById("imageInput");
//     const file = input.files[0];

//     if (!file) {
//         alert("Veuillez sélectionner une image");
//         return;
//     }

//     const formData = new FormData();
//     formData.append("image", file);

//     fetch("/predict", {
//         method: "POST",
//         body: formData
//     })
//         .then(res => res.json())
//         .then(data => {
//             document.getElementById("result").innerText =
//                 "Type de fissure détectée : " + data.class_name;
//         });
// }


function analyze() {
    const input = document.getElementById("imageInput");
    const resultText = document.getElementById("resultText");

    if (input.files.length === 0) {
        alert("Sélectionne une image !");
        return;
    }

    const formData = new FormData();
    formData.append("image", input.files[0]);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
        .then(res => res.json())
        .then(data => {
            resultText.innerText = "Classe détectée : " + data.class_name;

            document.getElementById("originalImg").src =
                "data:image/png;base64," + data.original;

            document.getElementById("overlayImg").src =
                "data:image/png;base64," + data.overlay;
        })
        .catch(err => {
            console.error(err);
            alert("Erreur serveur");
        });
}
