# GuardVision

> 基于 YOLO26、QT 的安全帽检测系统

## 核心依赖

+ [YOLO26](https://docs.ultralytics.com/zh/models/yolo26/#overview)
+ [QT](https://www.qt.io/)
+ [OpenCV](https://opencv.org/)

## 帮助文档

记录在项目在开发过程所涉及到的核心文档、命令、配置等

### 环境配置

1. HomeBrew 安装

	```bash
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    brew update
    brew -v
    ```

2. OpenCV 安装

    ```bash
    brew install opencv
    ```

3. Qt 安装，[下载地址](https://www.qt.io/development/download-qt-installer-oss)


+ 其他辅助命令：

    ```bash
    # 安装 Xcode 命令行
    xcode-select --install

    # 提示 Xcode 未安装的时候可以先检查一下环境变量是否配置
    echo $DEVELOPER_DIR
    # Xcode 环境变量未配置，通过一下命令配置
    echo 'export DEVELOPER_DIR=/Library/Developer/CommandLineTools' >> ~/.zshrc
    source ~/.zshrc

    # 配置 Xcode
    sudo xcode-select --switch /Library/Developer/CommandLineTools

    # 重置路径
    sudo xcode-select --reset
    ```

### 安全帽数据集准备

1. Ultralytics 官方建筑个人防护装备配置文件地址：[Construction-PPE](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/construction-ppe.yaml)

2. 在线标准工具 [LabelStudio](https://github.com/HumanSignal/label-studio) 安装命令

    ```bash
    # Requires Python >=3.10
    pip install label-studio
    # Start the server at http://localhost:8080
    label-studio start --port 8080
    ```

### 模型训练

1. 安装 `ultralytics`

    ```bash
    # 创建 conda 环境并激活
    conda create -n yolo_dev python=3.11
    conda activate yolo_dev

    # 升级 pip
    pip install --upgrade pip
    # 安装 ultralytics
    pip install -U ultralytics
    ```

2. 训练结果图

    <img src="assets/train_result_shell.png" width="100%">
    <img src="assets/train_result.png" width="100%">

+ 辅助命令

    ```bash
    # RuntimeError: Numpy is not available
    # 解决方法，卸载 2.x 并重新安装 1.x 版本
    pip uninstall numpy -y
    pip install "numpy<2"
    ```

### 模型转换与导出

<img src="assets/model_conv.png" width="100%">

训练好的模型存储在 `runs/detect/train` 目录下，我们需要将训练好的 `best.pt` 模型转换成 `.onnx` 格式，以便在 `QT` 中使用。

### 搭建QT桌面工程

1. 创建工程

2. 在 CMakeLists.txt 中配置以下内容：

    ```txt
    # 查找 OpenCV
    find_package(OpenCV REQUIRED)
    include_directories(${OpenCV_INCLUDE_DIRS})

    # 添加模型文件
    set(MODEL_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../script/runs/detect/train3/weights/best.onnx")
    set_source_files_properties(${MODEL_FILE} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)

    set(PROJECT_SOURCES
        main.cpp
        mainwindow.cpp
        mainwindow.h
        mainwindow.ui
        ${MODEL_FILE} # 新增模型文件
    )

    # 链接 Qt 和 OpenCV
    target_link_libraries(client PRIVATE Qt${QT_VERSION_MAJOR}::Widgets ${OpenCV_LIBS})
    ```

3. 修改 main.cpp 文件

    ```cpp
    #include "mainwindow.h"

    #include <QApplication>
    #include <QCoreApplication>
    #include <opencv2/opencv.hpp>
    #include <opencv2/dnn.hpp>
    #include <iostream>

    using namespace cv;
    using namespace cv::dnn;


    int main(int argc, char *argv[])
    {
        QApplication a(argc, argv);

        QString modelPath = QCoreApplication::applicationDirPath() + "/../Resources/best.onnx";
        Net net = readNetFromONNX(modelPath.toStdString());
        if (net.empty()) {
            std::cerr << "模型加载失败" << std::endl;
            return -1;
        }
        std::cout << "恭喜！GuardVision 已经成功识别到 YOLO26 大脑了！" << std::endl;

        MainWindow w;
        w.show();
        return a.exec();
    }
    ```

### 界面布局

<img src="assets/layout.png" width="100%">

界面部分样式，例如：Card 样式、数字框样式

```qss
# 背景色
#centralwidget {
	background-color: rgb(208, 208, 208);
}

# 卡片样式
#frameHeader {
    background-color: rgb(255, 255, 255);
}

# 目标数量
#labelTargetCount {
    border: 1px solid rgb(208, 208, 208);
}
```

### 图片检测与回显-1

<img src="assets/image_detect_show.png" width="100%">

1. 安装 `onnxruntime` 运行时库

    ```bash
    brew install onnxruntime
    ```

2. 修改 `CMAKEList.txt` 文件，引入 `onnxruntime` 运行时库：

    ```txt
    set(ONNXRUNTIME_ROOT "/usr/local/Cellar/onnxruntime/1.24.1")
    include_directories(${ONNXRUNTIME_ROOT}/include/onnxruntime)
    find_library(ORT_LIB onnxruntime PATHS "${ORT_PATH}/lib" REQUIRED)
    target_link_libraries(client PRIVATE Qt${QT_VERSION_MAJOR}::Widgets ${OpenCV_LIBS} ${ORT_LIB})
    ```

3. 修改 `mainwindow.h` 在头文件里把 OpenCV 的“大脑”存起来。

    ```cpp
    // ... 原有的 include ...
    #include <onnxruntime_cxx_api.h>

    QT_BEGIN_NAMESPACE
    namespace Ui { class MainWindow; }
    QT_END_NAMESPACE

    class MainWindow : public QMainWindow {
        Q_OBJECT

    public:
        MainWindow(QWidget *parent = nullptr);
        ~MainWindow();

    private slots:
        void on_btnImageDetect_clicked(); 

    private:
        Ui::MainWindow *ui;
        Ort::Env env;
        Ort::SessionOptions session_options;
        std::unique_ptr<Ort::Session> session;

        std::vector<std::string> classes{"helmet", "gloves", "vest", "boots", "goggles", "none", "Person", "no_helmet", "no_goggle", "no_gloves", "no_boots"}; // 类别
    };
    ```

4. 修改 `mainwindow.cpp` 添加图片检测逻辑

    A. 初始化（加载模型）

    ```cpp
    #include <QFileDialog>
    #include <QDebug>
    #include <opencv2/opencv.hpp>
    #include <onnxruntime_cxx_api.h>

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
    }
    ```

    B. 图片检测逻辑（点击按钮触发）

    ```cpp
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
        float scale_x = (float)frame.cols / 640.0f;
        float scale_y = (float)frame.rows / 640.0f;
        int count = 0;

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

                cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
                std::string label = (classId < classes.size() ? classes[classId] : "Obj") + " " + std::to_string(score).substr(0,4);
                cv::putText(frame, label, cv::Point(x1, y1 - 5), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
            }
        }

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
    ```

### 图片检测与回显-2

1. 新增未佩戴头盔的判断条件与数据回显

    ```cpp
    if (personCount > helmetCount) {
        int diff = personCount - helmetCount; // 未戴头盔的人数

        // 1. 获取当前时间
        QString timeStr = QDateTime::currentDateTime().toString("HH:mm:ss");

        // 2. 构建报警内容
        QString content = QString("检测到%1人,%2人未戴安全帽").arg(personCount).arg(diff);

        // 3. 插入表格 (在第一行插入，形成倒序排列)
        ui->tableWidget->insertRow(0);
        ui->tableWidget->setItem(0, 0, new QTableWidgetItem(timeStr));
        ui->tableWidget->setItem(0, 1, new QTableWidgetItem(content));
    }
    // 目标数量
    ui->label_det_num->setText(QString::number(personCount));
    ui->label_record_num->setText(QString::number(ui->tableWidget->rowCount()));
    ```

2. 新增数据清除的逻辑

    ```cpp
    void MainWindow::on_pushButton_4_clicked()
    {
        // 1. 清空表格所有行
        ui->tableWidget->setRowCount(0);
        
        // 2. 重置报警记录计数为 0
        ui->label_record_num->setText("0");
    }
    ```

### 视频检测与回显

1. 新增视频检测相关的槽函数、全局配置

    ```cpp
    private slots:
        void updateFrame();
    private:
        cv::VideoCapture capture;       // 视频读取对象
        QTimer *videoTimer;             // 定时器
        cv::Mat currentVideoFrame;      // 缓存当前帧
    ```

2. 添加视频检测逻辑

    A. 点击按钮触发定时器

    ```cpp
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
    ```

    B. 定时器触发的槽函数

    ```cpp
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
            // 参考单图检测的逻辑
        } catch (const std::exception& e) {
            qDebug() << "推理执行异常:" << e.what();
        }

        // 重新启动定时器，继续下一帧处理
        videoTimer->start(30);
    }
    ```

    C. 绑定定时刷新帧的信号槽，在析构函数中添加如下逻辑
    
    ```cpp
    // 绑定定时刷新帧的信号槽
    videoTimer = new QTimer(this);
    connect(videoTimer, &QTimer::timeout, this, &MainWindow::updateFrame);
    ```