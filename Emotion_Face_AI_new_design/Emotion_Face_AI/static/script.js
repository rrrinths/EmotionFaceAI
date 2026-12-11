document.addEventListener("DOMContentLoaded", () => {
    // --- ПОИСК ЭЛЕМЕНТОВ НА СТРАНИЦЕ ---
    const fileInput = document.getElementById('file');
    const fileLabel = document.getElementById('fileLabel');
    const audioPreview = document.getElementById('audioPreview');
    const audioPlayer = document.getElementById('audioPlayer');
    const uploadForm = document.getElementById('uploadForm');
    const submitBtn = document.getElementById('submitBtn');
    const loader = document.getElementById('loader');
    const btnText = document.querySelector('.btn-text');
    const recordBtn = document.getElementById('recordBtn');
    const statusText = document.getElementById('statusText');

    let mediaRecorder;
    let audioChunks = [];
    let isRecording = false;

    // ==========================================
    // 1. ПРЕДПРОСМОТР ЗАГРУЖЕННОГО ФАЙЛА
    // ==========================================
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                fileLabel.innerText = `✅ Выбран файл: ${file.name}`;
                const fileURL = URL.createObjectURL(file);
                audioPlayer.src = fileURL;
                audioPreview.classList.remove('hidden');
            }
        });
    }

    // ==========================================
    // 2. ЗАПИСЬ ГОЛОСА С МИКРОФОНА
    // ==========================================
    if (recordBtn) {
        recordBtn.addEventListener('click', async () => {
            if (!isRecording) {
                // Начинаем запись
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    // Выбираем только формат, который действительно поддерживает браузер.
                    const supportedTypes = [
                        'audio/webm;codecs=opus',
                        'audio/webm',
                        'audio/ogg;codecs=opus',
                        'audio/ogg',
                        'audio/mp4'
                    ];
                    const mimeType = supportedTypes.find(type => MediaRecorder.isTypeSupported(type));
                    if (!mimeType) {
                        stream.getTracks().forEach(track => track.stop());
                        throw new Error('Браузер не поддерживает подходящий формат аудиозаписи.');
                    }
                    mediaRecorder = new MediaRecorder(stream, { mimeType });
                    
                    mediaRecorder.ondataavailable = event => {
                        if (event.data.size > 0) {
                            audioChunks.push(event.data);
                        }
                    };

                    mediaRecorder.onstop = () => {
                        // Создаем аудиофайл из записанных кусочков
                        const actualMime = mediaRecorder.mimeType || mimeType;
                        const audioBlob = new Blob(audioChunks, { type: actualMime });
                        const extension = actualMime.includes('ogg') ? 'ogg'
                            : actualMime.includes('mp4') ? 'm4a'
                            : 'webm';
                        const audioFile = new File([audioBlob], `recorded_voice.${extension}`, { type: actualMime });
                        
                        // Подставляем этот файл в скрытый input формы, чтобы Flask его увидел
                        const dataTransfer = new DataTransfer();
                        dataTransfer.items.add(audioFile);
                        fileInput.files = dataTransfer.files;

                        // Показываем плеер для прослушивания
                        fileLabel.innerText = `✅ Запись готова`;
                        audioPlayer.src = URL.createObjectURL(audioBlob);
                        audioPreview.classList.remove('hidden');
                        
                        statusText.innerText = "Запись завершена! Нажмите «Распознать». Длительность записи должна быть не менее 2 секунд.";
                        recordBtn.innerText = "🎙️ Начать заново";
                        recordBtn.classList.remove("recording");
                        isRecording = false;
                        stream.getTracks().forEach(track => track.stop());
                    };

                    audioChunks = [];
                    mediaRecorder.start();
                    isRecording = true;
                    recordBtn.innerText = "⏹️ Остановить запись";
                    recordBtn.classList.add("recording");
                    statusText.innerText = "🔴 Идет запись... Говорите!";
                } catch (err) {
                    alert("Не удалось начать запись: " + (err.message || err));
                }
            } else {
                // Останавливаем запись
                mediaRecorder.stop();
            }
        });
    }

    // ==========================================
    // 3. АНИМАЦИЯ ЗАГРУЗКИ (СПИННЕР)
    // ==========================================
    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            if (fileInput.files.length === 0) {
                e.preventDefault();
                alert("Пожалуйста, выберите файл или запишите голос!");
                return;
            }
            // Меняем текст кнопки на спиннер
            btnText.classList.add('hidden');
            loader.classList.remove('hidden');
            submitBtn.style.pointerEvents = 'none';
            submitBtn.style.opacity = '0.8';
        });
    }

    // ==========================================
    // 4. ОТРИСОВКА ГРАФИКА (CHART.JS)
    // ==========================================
    const chartCanvas = document.getElementById('emotionChart');
    const dataScript = document.getElementById('chartData');
    
    if (chartCanvas && dataScript) {
        try {
            // Читаем данные из JSON-блока, который передал Flask
            const rawData = dataScript.textContent.trim();
            
            if (rawData) {
                const chartData = JSON.parse(rawData);
                
                const labels = chartData.map(item => `${item.emoji} ${item.name}`);
                const values = chartData.map(item => item.prob);
                
                new Chart(chartCanvas.getContext('2d'), {
                    type: 'bar',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Вероятность (%)',
                            data: values,
                            backgroundColor: [
                                'rgba(111, 85, 58, 0.9)',   // Главная эмоция (голубая)
                                'rgba(139, 111, 80, 0.6)',  // Вторая (синяя)
                                'rgba(199, 178, 153, 0.7)'  // Третья (серая)
                            ],
                            borderColor: [
                                '#6f553a', 
                                '#8b6f50', 
                                '#c7b299'
                            ],
                            borderWidth: 1,
                            borderRadius: 8
                        }]
                    },
                    options: {
                        indexAxis: 'y', // Горизонтальные столбцы
                        responsive: true,
                        maintainAspectRatio: false, // Важно, чтобы график заполнил блок
                        plugins: {
                            legend: { display: false },
                            tooltip: {
                                callbacks: {
                                    label: function(context) {
                                        return context.parsed.x + '%';
                                    }
                                }
                            }
                        },
                        scales: {
                            x: {
                                beginAtZero: true,
                                max: 100,
                                grid: { color: 'rgba(80, 60, 30, 0.08)' },
                                ticks: { color: '#7a6c5f' }
                            },
                            y: {
                                grid: { display: false },
                                ticks: { color: '#2b2420', font: { size: 14 } }
                            }
                        }
                    }
                });
                console.log("График успешно отрисован!");
            }
        } catch (e) {
            console.error("Ошибка при отрисовке графика:", e);
        }
    }
});