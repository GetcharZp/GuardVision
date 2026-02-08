#include "mainwindow.h"
#include "./ui_mainwindow.h"
#include <QFileDialog>
#include <QDebug>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <QTimer>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);
    try {
        QString modelPath = QCoreApplication::applicationDirPath() + "/../Resources/best.onnx";
        session = std::make_unique<Ort::Session>(env, modelPath.toStdString().c_str(), session_options);
        qDebug() << "YOLO26 模型加载成功！";
    } catch (const Ort::Exception& e) {
        qDebug() << "模型加载失败:" << e.what();
    }

    videoTimer = new QTimer(this);
    connect(videoTimer, &QTimer::timeout, this, &MainWindow::updateFrame);
}

MainWindow::~MainWindow()
{
    delete ui;
}

void MainWindow::on_pushButton_clicked()
{
    QString fileName = QFileDialog::getOpenFileName(this, "选择图片", "", "Images (*.jpg *.png *.jpeg)");
    if(fileName.isEmpty() || !session) return;

    cv::Mat frame = cv::imread(fileName.toStdString());
    if(frame.empty()) return;

    // 1. 预处理
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(640, 640));
    cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    resized.convertTo(resized, CV_32F, 1.0 / 255.0);

    // HWC -> CHW
    std::vector<float> input_tensor_values(1 * 3 * 640 * 640);
    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < 640; ++h) {
            for (int w = 0; w < 640; ++w) {
                input_tensor_values[c * 640 * 640 + h * 640 + w] = resized.at<cv::Vec3f>(h, w)[c];
            }
        }
    }

    // 2. 准备推理数据
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> input_shape = {1, 3, 640, 640};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());

    const char* input_names[] = {"images"};
    const char* output_names[] = {"output0"};

    // 3. 推理
    auto output_tensors = session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    float* floatArray = output_tensors[0].GetTensorMutableData<float>();

    // 4. 解析结果 [1, 300, 6]
    // x1 y1 x2 y2 score classId
    float scale_x = (float)frame.cols / 640.0f;
    float scale_y = (float)frame.rows / 640.0f;
    int count = 0;
    int persorCount = 0;
    int helmetCount = 0;

    for (int i = 0; i < 300; i++) {
        float* row = floatArray + (i * 6);
        float score = row[4];
        if (score > 0.45f) {
            count++;
            int classId = static_cast<int>(row[5]);
            int x1 = static_cast<int>(row[0] * scale_x);
            int y1 = static_cast<int>(row[1] * scale_y);
            int x2 = static_cast<int>(row[2] * scale_x);
            int y2 = static_cast<int>(row[3] * scale_y);

            if (classId == 6) {
                persorCount ++;
            } else if (classId == 0) {
                helmetCount ++;
            }

            cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
            std::string label = (classId < classes.size() ? classes[classId] : "Obj") + " " + std::to_string(score).substr(0,4);
            cv::putText(frame, label, cv::Point(x1, y1 - 5), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        }
    }

    if (persorCount > helmetCount) {
        int diff = persorCount - helmetCount;
        QString timeStr = QDateTime::currentDateTime().toString("HH:mm:ss");
        QString content = QString("检测到%1人,%2人未戴安全帽").arg(persorCount).arg(diff);

        ui->tableWidget->insertRow(0);
        ui->tableWidget->setItem(0, 0, new QTableWidgetItem(timeStr));
        ui->tableWidget->setItem(0, 1, new QTableWidgetItem(content));
    }
    ui->label_record_num->setText(QString::number(ui->tableWidget->rowCount()));
    ui->label_det_num->setText(QString::number(persorCount));

    // 5. 显示
    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
    QImage qimg(rgb.data, rgb.cols, rgb.rows, rgb.step, QImage::Format_RGB888);
    QSize labelSize = ui->label_show->size();
    QPixmap pixmap = QPixmap::fromImage(qimg).scaled(labelSize,
                                                     Qt::KeepAspectRatio,
                                                     Qt::SmoothTransformation);
    ui->label_show->setAlignment(Qt::AlignCenter);
    ui->label_show->setPixmap(pixmap);
}


void MainWindow::on_pushButton_4_clicked()
{
    ui->tableWidget->setRowCount(0);
    ui->label_record_num->setText("0");
}


void MainWindow::on_pushButton_2_clicked()
{
    QString fileName = QFileDialog::getOpenFileName(this, "选择视频", "", "Video (*.mp4 *.avi *.mov)");
    if (fileName.isEmpty()) return;

    // 如果之前在播，先停止
    if (videoTimer->isActive()) videoTimer->stop();

    capture.open(fileName.toStdString());
    if (!capture.isOpened()) {
        qDebug() << "无法打开视频文件";
        return;
    }

    ui->label_status->setText("视频检测中...");
    videoTimer->start(30); // 约 33 帧/秒
}

void MainWindow::updateFrame()
{
    // 立即停止定时器，防止推理时间过长导致函数重入
    videoTimer->stop();

    // 读取视频帧并进行有效性检查
    if (!capture.read(currentVideoFrame) || currentVideoFrame.empty()) {
        ui->label_status->setText("视频播放结束");
        return;
    }

    try {
        // 1. 预处理
        cv::Mat resized;
        cv::resize(currentVideoFrame, resized, cv::Size(640, 640));
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        resized.convertTo(resized, CV_32F, 1.0 / 255.0);

        // HWC -> CHW
        std::vector<float> input_tensor_values(1 * 3 * 640 * 640);
        for (int c = 0; c < 3; ++c) {
            for (int h = 0; h < 640; ++h) {
                for (int w = 0; w < 640; ++w) {
                    input_tensor_values[c * 640 * 640 + h * 640 + w] = resized.at<cv::Vec3f>(h, w)[c];
                }
            }
        }

        // 2. 准备推理数据
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<int64_t> input_shape = {1, 3, 640, 640};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());

        const char* input_names[] = {"images"};
        const char* output_names[] = {"output0"};

        // 3. 推理
        auto output_tensors = session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
        float* floatArray = output_tensors[0].GetTensorMutableData<float>();

        // 4. 解析结果 [1, 300, 6]
        // x1 y1 x2 y2 score classId
        float scale_x = (float)currentVideoFrame.cols / 640.0f;
        float scale_y = (float)currentVideoFrame.rows / 640.0f;
        int count = 0;
        int persorCount = 0;
        int helmetCount = 0;

        for (int i = 0; i < 300; i++) {
            float* row = floatArray + (i * 6);
            float score = row[4];
            if (score > 0.45f) {
                count++;
                int classId = static_cast<int>(row[5]);
                int x1 = static_cast<int>(row[0] * scale_x);
                int y1 = static_cast<int>(row[1] * scale_y);
                int x2 = static_cast<int>(row[2] * scale_x);
                int y2 = static_cast<int>(row[3] * scale_y);

                if (classId == 6) {
                    persorCount ++;
                } else if (classId == 0) {
                    helmetCount ++;
                }

                cv::rectangle(currentVideoFrame, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
                std::string label = (classId < classes.size() ? classes[classId] : "Obj") + " " + std::to_string(score).substr(0,4);
                cv::putText(currentVideoFrame, label, cv::Point(x1, y1 - 5), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
            }
        }

        if (persorCount > helmetCount) {
            QString timeStr = QDateTime::currentDateTime().toString("HH:mm:ss");
            bool isDuplicate = (ui->tableWidget->rowCount() > 0 && ui->tableWidget->item(0,0)->text() == timeStr);

            if (!isDuplicate) {
                int diff = persorCount - helmetCount;
                QString content = QString("检测到%1人,%2人未戴安全帽").arg(persorCount).arg(diff);

                ui->tableWidget->insertRow(0);
                ui->tableWidget->setItem(0, 0, new QTableWidgetItem(timeStr));
                ui->tableWidget->setItem(0, 1, new QTableWidgetItem(content));
            }
        }
        ui->label_record_num->setText(QString::number(ui->tableWidget->rowCount()));
        ui->label_det_num->setText(QString::number(persorCount));

        // 5. 显示
        cv::Mat rgb;
        cv::cvtColor(currentVideoFrame, rgb, cv::COLOR_BGR2RGB);
        QImage qimg(rgb.data, rgb.cols, rgb.rows, rgb.step, QImage::Format_RGB888);
        QSize labelSize = ui->label_show->size();
        QPixmap pixmap = QPixmap::fromImage(qimg).scaled(labelSize,
                                                         Qt::KeepAspectRatio,
                                                         Qt::SmoothTransformation);
        ui->label_show->setAlignment(Qt::AlignCenter);
        ui->label_show->setPixmap(pixmap);
    } catch (const std::exception& e) {
        qDebug() << "推理执行异常:" << e.what();
    }

    // 重新启动定时器，继续下一帧处理
    videoTimer->start(30);
}
